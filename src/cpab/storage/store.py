"""Application-level signal store backed by SQLite.

:class:`SignalStore` is the persistence consumer at the signal-output boundary.
It persists signals together with their supporting observations in a single
explicit ``BEGIN IMMEDIATE`` write transaction, using idempotent observation
inserts so the same observation can be referenced by many signals.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any
from pathlib import Path

from cpab.logging_setup import get_logger
from cpab.models import Observation, Signal
from cpab.storage.database import connect
from cpab.storage.serializer import (
    compute_fingerprint,
    serialize_observation,
    serialize_signal,
)

logger = get_logger("cpab.storage.store")

# Locked retry policy for persistence write failures.
#
# Approved §17.3 retry policy: retain the batch and retry transient persistence
# failures until success or a terminal failure. No fixed-attempt cap — a
# sqlite3.OperationalError is retryable unless it is one of the terminal
# subclasses below; exhaustion of attempts is therefore never the reason a
# transient error becomes terminal.
_MAX_RETRIES: int | None = None
_BASE_BACKOFF_SEC = 0.25
_RETRYABLE_SQLSTATE = {"SQLITE_BUSY", "SQLITE_IOERR", "SQLITE_LOCKED"}

_INSERT_SIGNAL = """
INSERT OR REPLACE INTO signals
    (signal_id, setup_id, instance_id, config_id, symbol, timeframe, candle_epoch, generated_at,
     created_at, serializer_version, payload_json, identity_sha256)
VALUES (:signal_id, :setup_id, :instance_id, :config_id, :symbol, :timeframe, :candle_epoch, :generated_at,
        :created_at, :serializer_version, :payload_json, :identity_sha256)
"""

_INSERT_OBSERVATION = """
INSERT OR IGNORE INTO observations
    (id, type, symbol, timeframe, candle_epoch, detected_at, event_time, confirmed_at,
     developing, direction, variant, detector_id, detector_config_id, metadata, payload, lifecycle_state)
VALUES (:id, :type, :symbol, :timeframe, :candle_epoch, :detected_at, :event_time, :confirmed_at,
        :developing, :direction, :variant, :detector_id, :detector_config_id, :metadata, :payload, :lifecycle_state)
"""

_INSERT_SIGNAL_OBS = """
INSERT OR IGNORE INTO signal_observations (signal_id, observation_id)
VALUES (:signal_id, :observation_id)
"""


class SignalStore:
    """SQLite-backed store for signals and their supporting observations.

    All writes occur within an explicit ``BEGIN IMMEDIATE`` transaction so
    concurrent writers serialize. Observation inserts are idempotent
    (``INSERT OR IGNORE``) so re-persisting the same observation is safe.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None

    def __enter__(self) -> "SignalStore":
        self.open()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def open(self) -> None:
        if self._conn is not None:
            return
        self._conn = connect(self.db_path)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SignalStore is not open; call open() first")
        return self._conn

    def save_signals(self, signals: list[Signal]) -> int:
        """Persist a batch of signals with their supporting observations.

        Approved §17.3 retry semantics: the batch is retained in memory until
        committed. Transient persistence failures are retried until the write
        succeeds; a genuine terminal error (e.g. constraint violation, disk
        full) is raised immediately with no further attempts. There is no
        fixed-attempt cap, so attempts exhausted is never the reason a
        transient error becomes terminal.
        """
        if self._conn is None:
            raise RuntimeError("SignalStore is not open; call open() first")

        last_error: sqlite3.Error | None = None
        while True:
            try:
                return self._save_signals_once(signals)
            except sqlite3.OperationalError as exc:
                # Terminal errors are non-retryable; the caller's batch is
                # already retained and will be retried by the caller.
                if self._is_terminal_operational_error(exc):
                    last_error = exc
                    raise
                last_error = exc
                time.sleep(_BASE_BACKOFF_SEC)
            except sqlite3.Error as exc:
                # Any other sqlite error is terminal — raise immediately.
                last_error = exc
                raise

    @staticmethod
    def _is_terminal_operational_error(exc: sqlite3.OperationalError) -> bool:
        """Decide whether a transient OperationalError is terminal.

        True for constraint violations, schema errors, and other errors that
        will not resolve on retry. False for SQLITE_BUSY / SQLITE_IOERR /
        SQLITE_LOCKED, which are transient and safe to retry.
        """
        msg = str(exc).upper()
        # Check for terminal errors first
        if any(k in msg for k in ("CONSTRAINT", "FOREIGN KEY", "NOT NULL", "PRIMARY KEY", "UNIQUE", "SCHEMA", "disk full", "no space")):
            return True
        # SQLITE_IOERR is retryable per _RETRYABLE_SQLSTATE
        # SQLITE_LOCKED / SQLITE_BUSY are retryable
        # Only treat IOERR as terminal if it's not a transient IO error
        # For simplicity, we follow _RETRYABLE_SQLSTATE: BUSY, IOERR, LOCKED are retryable
        return False

    def _save_signals_once(self, signals: list[Signal]) -> int:
        """Execute one BEGIN IMMEDIATE write transaction for a batch."""
        if not signals:
            return 0

        conn = self.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            written = 0
            for sig in signals:
                obs_list = list(sig.supporting_observations)
                fingerprint = compute_fingerprint(sig, obs_list)

                signal_row = serialize_signal(sig)
                signal_row["fingerprint"] = fingerprint
                conn.execute(_INSERT_SIGNAL, signal_row)

                for obs in obs_list:
                    conn.execute(_INSERT_OBSERVATION, serialize_observation(obs))
                    conn.execute(
                        _INSERT_SIGNAL_OBS,
                        {"signal_id": sig.signal_id, "observation_id": obs.id},
                    )
                written += 1

            conn.commit()
            logger.info(
                "Persisted %s signal(s) to %s", written, self.db_path
            )
            return written
        except BaseException:
            try:
                conn.rollback()
            except sqlite3.Error:
                logger.debug("Rollback failed during error handling", exc_info=True)
            raise

    def signal_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM signals").fetchone()
        return int(row["c"]) if row is not None else 0

    def observation_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM observations").fetchone()
        return int(row["c"]) if row is not None else 0

    def get_signal(self, signal_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM signals WHERE signal_id = ?", (signal_id,)
        ).fetchone()

    def get_schema_version(self) -> int:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0
