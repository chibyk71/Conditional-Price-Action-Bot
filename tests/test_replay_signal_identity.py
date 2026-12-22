"""Focused coverage: replay path uses Signal.signal_id (not obsolete .id)."""

from __future__ import annotations

import time

from cpab.models import Signal
from cpab.replay.driver import ReplayResult


def _signal(sid: str, setup_id: str = "s1") -> Signal:
    return Signal(
        signal_id=sid,
        setup_id=setup_id,
        instance_id="setupinst:bbbbbbbbbbbbbbbbbbbbbbbb",
        config_id="setupcfg:cccccccccccccccccccccccc",
        symbol="R_100",
        timeframe="1m",
        candle_epoch=1_700_000_000,
        generated_at=time.time(),
        created_at="2026-01-01T00:00:00Z",
        metadata={"kind": "setup"},
    )


def test_replay_result_to_dict_uses_signal_id():
    """ReplayResult.to_dict must expose canonical signal_id values."""
    s1 = _signal("sigsetup:aaaaaaaaaaaaaaaaaaaaaaa1")
    s2 = _signal("sigsetup:aaaaaaaaaaaaaaaaaaaaaaa2")
    result = ReplayResult(
        cycles=[],
        final_setup_states={},
        signals=[s1, s2],
        type_report_warnings=(),
        required_types=(),
        wired_types=(),
    )
    d = result.to_dict()
    assert d["signal_ids"] == [s1.signal_id, s2.signal_id]
    assert all(isinstance(x, str) and x.startswith("sigsetup:") for x in d["signal_ids"])
    # Must not rely on an obsolete .id attribute
    assert not hasattr(s1, "id")


def test_signal_identity_comparison_uses_signal_id():
    """Identity comparison / dedup paths compare signal_id strings."""
    a = _signal("sigsetup:sameiddddddddddddddddddd")
    b = _signal("sigsetup:sameiddddddddddddddddddd")
    c = _signal("sigsetup:differentiddddddddddddd")
    assert a.signal_id == b.signal_id
    assert a.signal_id != c.signal_id
    ids = [s.signal_id for s in [a, b, c]]
    assert ids.count(a.signal_id) == 2
    assert len(set(ids)) == 2
