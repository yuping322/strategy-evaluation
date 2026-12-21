"""Gate 2, Gate 3, and persistent TrialLedger tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.execution.replay import ReplayResult
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
from strategy_evaluation.ledger.trial_ledger import TrialLedger


def _dummy_replay(
    *,
    fill_50w: float = 0.98,
    fill_100w: float = 0.99,
    excess_2x: float = 0.08,
    ann_to: float = 3.0,
    daily_excess: pd.Series | None = None,
) -> ReplayResult:
    dates = pd.bdate_range("2022-01-04", periods=504)
    ex = daily_excess if daily_excess is not None else pd.Series(0.0005, index=dates)
    return ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex - 0.0001,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ex,
        excess_returns_2x=ex - 0.0001,
        ann_turnover_1way=ann_to,
        cagr_1x=0.12,
        excess_cagr_1x=0.10,
        excess_cagr_2x=excess_2x,
        sharpe_1x=1.5,
        max_drawdown_1x=0.08,
        fill_ratio_50w=fill_50w,
        fill_ratio_100w=fill_100w,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.05,
    )


def test_gate2_rejects_low_fill_ratio_and_track_turnover() -> None:
    low_freq_card = load_strategy_card(
        {
            "strategy_id": "s1",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "tranche_divisor": 1,
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "non_factor",
        }
    )
    mid_freq_card = load_strategy_card(
        {
            "strategy_id": "s2",
            "track": "mid_freq",
            "rebalance_type": "periodic",
            "tranche_divisor": 1,
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "non_factor",
        }
    )
    # 6.0x turnover fails low_freq (4.5x cap) but passes mid_freq (8.0x cap)
    rep_to = _dummy_replay(ann_to=6.0)
    assert not run_gate2(card=low_freq_card, replay=rep_to).passed
    assert run_gate2(card=mid_freq_card, replay=rep_to).passed

    # 50w fill < 0.90 fails
    rep_fill = _dummy_replay(fill_50w=0.82)
    g2 = run_gate2(card=low_freq_card, replay=rep_fill)
    assert not g2.passed
    assert any("LOT_SIZING_50W_FAIL" in r for r in g2.reasons)


def test_gate3_rejects_high_pbo_and_dsr_responds_to_trial_ledger(tmp_path) -> None:
    dates = pd.bdate_range("2022-01-04", periods=504)
    rng = np.random.default_rng(7)
    bad_ex = pd.Series(rng.normal(-0.001, 0.01, size=len(dates)), index=dates)
    g3_bad = run_gate3(replay=_dummy_replay(daily_excess=bad_ex), pit_factors_5f=None, n_trials=1)
    assert not g3_bad.passed

    good_ex = pd.Series(rng.normal(0.0005, 0.008, size=len(dates)), index=dates)
    g3_t1 = run_gate3(replay=_dummy_replay(daily_excess=good_ex), pit_factors_5f=None, n_trials=1)
    g3_t50 = run_gate3(replay=_dummy_replay(daily_excess=good_ex), pit_factors_5f=None, n_trials=50)
    assert g3_t50.dsr < g3_t1.dsr

    ledger = TrialLedger(tmp_path / "trials.jsonl")
    assert ledger.count_trials(scope="strategy", family_id="fam_a") == 0
    ledger.record(
        scope="strategy",
        family_id="fam_a",
        subject_id="strat_a",
        preset_or_profile="p1",
        verdict="PASS",
        sharpe=1.2,
    )
    assert ledger.count_trials(scope="strategy", family_id="fam_a") == 1
