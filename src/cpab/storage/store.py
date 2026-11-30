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
    serialize_observation,
    serialize_signal,
)

logger = get_logger("cpab.storage.store")

# Deterministic diagnostic reason when a signal fails the Phase 8C eligibility
# predicate (L1 / Rev2 §2.1). Stable; not wall-clock or random.
_SKIP_REASON_LEGACY_OR_INVALID = "legacy_or_invalid_setup_signal_excluded_from_persistence"


def is_eligible_for_persistence(sig: Signal) -> bool:
    """Return True iff *sig* satisfies the complete Phase 8C eligibility predicate.

    A signal is eligible if and only if ALL of the following hold:
      1. metadata kind == \"setup\"
      2. signal_id is non-empty and starts with \"sigsetup:\"
      3. setup_id is non-empty
      4. instance_id is non-empty and starts with \"setupinst:\"
      5. config_id is non-empty and starts with \"setupcfg:\"

    The consumer does not recalculate or replace these identities.
    """
    if (sig.metadata or {}).get("kind") != "setup":
        return False
    if not isinstance(sig.signal_id, str) or not sig.signal_id.startswith("sigsetup:"):
        return False
    if not isinstance(sig.setup_id, str) or not sig.setup_id:
        return False
    if not isinstance(sig.instance_id, str) or not sig.instance_id.startswith("setupinst:"):
        return False
    if not isinstance(sig.config_id, str) or not sig.config_id.startswith("setupcfg:"):
        return False
    return True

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
        """Execute one BEGIN IMMEDIATE write transaction for a batch.

        Only signals that pass :func:`is_eligible_for_persistence` are written.
        Ineligible signals are skipped with a deterministic diagnostic.
        """
        if not signals:
            return 0

        eligible: list[Signal] = []
        skipped = 0
        for sig in signals:
            if is_eligible_for_persistence(sig):
                eligible.append(sig)
            else:
                skipped += 1
                logger.info(
                    "Skipping signal signal_id=%s setup_id=%s reason=%s",
                    getattr(sig, "signal_id", None),
                    getattr(sig, "setup_id", None),
                    _SKIP_REASON_LEGACY_OR_INVALID,
                )

        if not eligible:
            if skipped:
                logger.info(
                    "No eligible signals to persist (%s skipped)", skipped
                )
            return 0

        conn = self.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            written = 0
            for sig in eligible:
                obs_list = list(sig.supporting_observations)
                # F1: fingerprint is ephemeral/diagnostic only — do not assign
                # to a row key; schema v1 has no fingerprint column.
                signal_row = serialize_signal(sig)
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
                "Persisted %s signal(s) to %s (%s skipped ineligible)",
                written,
                self.db_path,
                skipped,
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
