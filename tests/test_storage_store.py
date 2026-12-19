"""Phase 8C — SignalStore persistence (A17–A20).

Locked behaviour (§17.1 / integration):
  - SQLite is the sole authoritative signal store.
  - Explicit write transaction: BEGIN IMMEDIATE.
  - Retain returned eligible batches in memory until committed.
  - Do not call evaluate_once() again while a batch remains unpersisted.
  - Retry policy on transient write failures (retry-until-success-or-terminal).
  - JSON and JSONL are exports only, never primary persistence.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from unittest.mock import patch

from cpab.models import Observation, Signal
from cpab.storage.store import SignalStore


def _make_observation(oid="obs-1", **overrides):
    data = dict(
        id=oid, type="bullish_engulfing", symbol="R_100", timeframe="1m",
        candle_epoch=1700000000, detected_at=time.time(),
        event_time=1700000000, confirmed_at=1700000000, developing=False,
        direction="bullish", variant=None, detector_id="engulfing",
        detector_config_id=None, metadata={}, payload={}, lifecycle_state=None,
    )
    data.update(overrides)
    return Observation(**data)


def _make_signal(
    sid="sigsetup:aaaaaaaaaaaaaaaaaaaaaaaa",
    setup_id="setup-1",
    instance_id="setupinst:bbbbbbbbbbbbbbbbbbbbbbbb",
    config_id="setupcfg:cccccccccccccccccccccccc",
    **overrides,
):
    """Default factory produces an eligible Phase 8C setup-lifecycle signal."""
    obs = _make_observation()
    data = dict(
        signal_id=sid,
        setup_id=setup_id,
        instance_id=instance_id,
        config_id=config_id,
        symbol="R_100",
        timeframe="1m",
        candle_epoch=1700000000,
        generated_at=time.time(),
        created_at="2026-01-01T00:00:00Z",
        supporting_observations=[obs],
        reasons=["r1"],
        payload_json={},
        identity_sha256="",
        metadata={"kind": "setup"},
    )
    data.update(overrides)
    return Signal(**data)


# -- A17: save_signals persists signals + observations ---------------------

def test_save_signals_persists_signal_and_observations(tmp_path):
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        sig = _make_signal()
        n = store.save_signals([sig])
        assert n == 1
        assert store.signal_count() == 1
        assert store.observation_count() == 1

        row = store.get_signal(sig.signal_id)
        assert row is not None
        assert row["setup_id"] == sig.setup_id
        assert row["symbol"] == sig.symbol
        assert row["identity_sha256"] == sig.identity_sha256
    finally:
        store.close()


def test_save_signals_idempotent_observations(tmp_path):
    """Same observation referenced by multiple signals is stored once."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        obs = _make_observation()
        sig_a = _make_signal(sid="sigsetup:aaaaaaaaaaaaaaaaaaaaaaa1", setup_id="setup-a", supporting_observations=[obs])
        sig_b = _make_signal(sid="sigsetup:aaaaaaaaaaaaaaaaaaaaaaa2", setup_id="setup-b", supporting_observations=[obs])
        store.save_signals([sig_a, sig_b])
        assert store.signal_count() == 2
        assert store.observation_count() == 1  # same obs, stored once
    finally:
        store.close()


def test_save_signals_empty_batch(tmp_path):
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        assert store.save_signals([]) == 0
        assert store.signal_count() == 0
    finally:
        store.close()


# -- A18: retry on transient failure ---------------------------------------

def test_retry_on_operational_error(tmp_path):
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        sig = _make_signal()
        call_count = {"n": 0}
        original = store._save_signals_once

        def flaky(signals):
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise sqlite3.OperationalError("database is locked")
            return original(signals)

        with patch.object(store, "_save_signals_once", side_effect=flaky):
            n = store.save_signals([sig])
            assert n == 1
            assert call_count["n"] >= 3
    finally:
        store.close()


# -- A19: one-shot failure path -> nonzero exit (covered in integration) ---


# -- A20: store schema version ---------------------------------------------

def test_store_schema_version(tmp_path):
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        assert store.get_schema_version() == 1
    finally:
        store.close()


# -- Phase 8C Rev2 eligibility gate ----------------------------------------

def test_legacy_condition_signal_not_persisted(tmp_path):
    """Legacy signals (no kind=setup, empty identities) are excluded."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        legacy = _make_signal(
            sid="uuid-style-id",
            setup_id="cond-legacy",
            instance_id="",
            config_id="",
            metadata={},  # no kind=setup
        )
        n = store.save_signals([legacy])
        assert n == 0
        assert store.signal_count() == 0
    finally:
        store.close()


def test_ineligible_signal_emits_exclusion_diagnostic(tmp_path, caplog):
    """Ineligible signal is excluded and emits the deterministic diagnostic reason."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        legacy = _make_signal(
            sid="uuid-style-id",
            setup_id="cond-legacy",
            instance_id="",
            config_id="",
            metadata={},  # no kind=setup
        )
        with caplog.at_level(logging.INFO, logger="cpab.storage.store"):
            n = store.save_signals([legacy])
        assert n == 0
        assert store.signal_count() == 0
        assert any(
            "legacy_or_invalid_setup_signal_excluded_from_persistence" in rec.getMessage()
            for rec in caplog.records
        ), "expected deterministic exclusion diagnostic on ineligible signal"
        assert any(
            "uuid-style-id" in rec.getMessage() and "reason=" in rec.getMessage()
            for rec in caplog.records
        ), "diagnostic should be associated with the excluded signal_id"
    finally:
        store.close()


def test_kind_setup_alone_insufficient(tmp_path):
    """metadata kind=setup alone does not make a signal eligible."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        # kind set, but IDs lack required prefixes / are empty
        only_kind = _make_signal(
            sid="not-a-sigsetup-id",
            setup_id="setup-1",
            instance_id="inst-1",
            config_id="cfg-1",
            metadata={"kind": "setup"},
        )
        n = store.save_signals([only_kind])
        assert n == 0
        assert store.signal_count() == 0
    finally:
        store.close()


def test_each_predicate_failure_excludes(tmp_path):
    """Each individual failed predicate condition causes exclusion."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        base = dict(
            sid="sigsetup:aaaaaaaaaaaaaaaaaaaaaaaa",
            setup_id="setup-1",
            instance_id="setupinst:bbbbbbbbbbbbbbbbbbbbbbbb",
            config_id="setupcfg:cccccccccccccccccccccccc",
            metadata={"kind": "setup"},
        )
        # Missing kind
        assert store.save_signals([_make_signal(**{**base, "metadata": {}})]) == 0
        # Bad signal_id prefix
        assert store.save_signals([_make_signal(**{**base, "sid": "other:xxx"})]) == 0
        # Empty setup_id
        assert store.save_signals([_make_signal(**{**base, "setup_id": ""})]) == 0
        # Bad instance_id prefix
        assert store.save_signals([_make_signal(**{**base, "instance_id": "x"})]) == 0
        # Bad config_id prefix
        assert store.save_signals([_make_signal(**{**base, "config_id": "y"})]) == 0
        assert store.signal_count() == 0
    finally:
        store.close()


def test_setup_lifecycle_signal_persisted_with_identities(tmp_path):
    """Eligible setup-lifecycle signal is written with identity columns intact."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        sig = _make_signal()
        n = store.save_signals([sig])
        assert n == 1
        row = store.get_signal(sig.signal_id)
        assert row is not None
        assert row["signal_id"] == sig.signal_id
        assert row["setup_id"] == sig.setup_id
        assert row["instance_id"] == sig.instance_id
        assert row["config_id"] == sig.config_id
        assert row["instance_id"].startswith("setupinst:")
        assert row["config_id"].startswith("setupcfg:")
        # Schema has no fingerprint column
        assert "fingerprint" not in row.keys()
    finally:
        store.close()


def test_mixed_batch_only_eligible_setup_persisted(tmp_path):
    """Mixed batch: only eligible setup signals are written."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        eligible = _make_signal(sid="sigsetup:dddddddddddddddddddddddd")
        legacy = _make_signal(
            sid="legacy-uuid",
            setup_id="cond-x",
            instance_id="",
            config_id="",
            metadata={},
        )
        n = store.save_signals([legacy, eligible])
        assert n == 1
        assert store.signal_count() == 1
        assert store.get_signal(eligible.signal_id) is not None
        assert store.get_signal(legacy.signal_id) is None
    finally:
        store.close()


def test_save_signals_does_not_write_fingerprint_key(tmp_path):
    """Insert succeeds; row has no dependence on a fingerprint key/column."""
    db = str(tmp_path / "store.sqlite3")
    store = SignalStore(db)
    store.open()
    try:
        sig = _make_signal()
        store.save_signals([sig])
        cols = [
            r[1]
            for r in store.conn.execute("PRAGMA table_info(signals)").fetchall()
        ]
        assert "fingerprint" not in cols
        row = store.get_signal(sig.signal_id)
        assert row is not None
        assert store.get_schema_version() == 1
    finally:
        store.close()


def test_to_dict_includes_instance_and_config_id():
    """Signal.to_dict() must include instance_id and config_id (contract §2.3)."""
    sig = _make_signal()
    d = sig.to_dict()
    assert "instance_id" in d
    assert "config_id" in d
    assert d["instance_id"] == sig.instance_id
    assert d["config_id"] == sig.config_id
    assert d["signal_id"] == sig.signal_id
    assert d["setup_id"] == sig.setup_id
    assert "condition_id" not in d
