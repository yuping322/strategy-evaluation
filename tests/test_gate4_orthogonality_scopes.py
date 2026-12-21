"""Gate 4 tests: incremental missing-bundle refusal, stale warning, standalone_new_track."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from strategy_evaluation.bundle.reference import BundleMissingError, load_reference_bundle
from strategy_evaluation.execution.replay import ReplayResult
from strategy_evaluation.gates.gate4_orthogonality import run_gate4


def _replay_from_series(s: pd.Series) -> ReplayResult:
    return ReplayResult(
        daily_returns_1x=s,
        daily_returns_2x=s,
        daily_returns_next_open=s,
        benchmark_returns=pd.Series(0.0, index=s.index),
        excess_returns_1x=s,
        excess_returns_2x=s,
        ann_turnover_1way=2.0,
        cagr_1x=0.10,
        excess_cagr_1x=0.08,
        excess_cagr_2x=0.06,
        sharpe_1x=1.2,
        max_drawdown_1x=0.08,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
    )


def test_incremental_missing_bundle_raises_never_forges_pass() -> None:
    dates = pd.bdate_range("2022-01-04", periods=100)
    rep = _replay_from_series(pd.Series(0.001, index=dates))
    with pytest.raises(BundleMissingError):
        run_gate4(replay=rep, reference_bundle=None, ortho_scope="incremental")


def test_standalone_new_track_allows_missing_bundle_and_tags_scope() -> None:
    dates = pd.bdate_range("2022-01-04", periods=100)
    rep = _replay_from_series(pd.Series(0.001, index=dates))
    res = run_gate4(replay=rep, reference_bundle=None, ortho_scope="standalone_new_track")
    assert res.passed
    assert res.orthogonality_scope == "standalone_new_track"


def test_stale_bundle_emits_warning(tmp_path, reference_bundle) -> None:
    # Rewrite meta with 45-day-old timestamp
    meta_path = reference_bundle.bundle_dir / "bundle_meta.json"
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    meta_path.write_text(
        json.dumps({"bundle_version": "old", "generated_at": old_ts}),
        encoding="utf-8",
    )
    stale_bundle = load_reference_bundle(reference_bundle.bundle_dir)
    assert stale_bundle.is_stale
    rep = _replay_from_series(pd.Series(0.001, index=stale_bundle.live_engine_returns.index))
    res = run_gate4(replay=rep, reference_bundle=stale_bundle, ortho_scope="incremental")
    assert any("WARN:BUNDLE_STALE" in w for w in res.soft_warnings)
