"""Comprehensive v0.3.3 closeout hardening & regression test suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation import __version__
from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts.card import PresetSpec, StrategyCard, load_strategy_card
from strategy_evaluation.data.qdata_lake import load_qdata_benchmark_returns
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    ReplayResult,
    prepare_market_panel,
    run_strategy_replay,
)
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
from strategy_evaluation.gates.gate4_orthogonality import run_gate4
from strategy_evaluation.gates.runner import _resolve_replay_semantics


def _make_market(n_days: int = 80, n_syms: int = 8, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    rows = []
    industries = ["Bank", "Tech", "Consumer", "Pharma"]
    for i in range(n_syms):
        sym = f"0000{i + 1:02d}.SZ"
        px = 12.0 + i * 2.0
        for d in dates:
            px = max(2.0, px * (1.0 + float(rng.normal(0.0005, 0.012))))
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": px * 0.999,
                    "close": px,
                    "vwap": px,
                    "raw_close": px,
                    "adv20": 150_000_000.0,
                    "industry": industries[i % len(industries)],
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                }
            )
    return pd.DataFrame(rows)


def _dummy_replay(
    *,
    dates: pd.DatetimeIndex,
    daily_ret: pd.Series,
    excess_ret: pd.Series | None = None,
    ann_turnover_1way: float = 2.0,
    cagr_1x: float = 0.15,
    excess_cagr_2x: float = 0.08,
    fill_50w: float = 0.96,
    fill_100w: float = 0.97,
    illiquid_share: float = 0.0,
    next_open_decay: float = 0.05,
    blocked_buy_rate: float = 0.0,
    locked_sell_rate: float = 0.0,
    active_days: int | None = None,
    total_days: int | None = None,
    avg_gross_exposure: float = 0.95,
    avg_net_return_per_trade_2x: float = 0.005,
) -> ReplayResult:
    ex = excess_ret if excess_ret is not None else daily_ret
    n = len(dates)
    return ReplayResult(
        daily_returns_1x=daily_ret,
        daily_returns_2x=daily_ret - 0.0001,
        daily_returns_next_open=daily_ret,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=ann_turnover_1way,
        cagr_1x=cagr_1x,
        excess_cagr_1x=excess_cagr_2x + 0.01,
        excess_cagr_2x=excess_cagr_2x,
        sharpe_1x=1.5,
        max_drawdown_1x=0.10,
        fill_ratio_50w=fill_50w,
        fill_ratio_100w=fill_100w,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=next_open_decay,
        illiquid_weight_share=illiquid_share,
        blocked_buy_rate=blocked_buy_rate,
        locked_sell_rate=locked_sell_rate,
        active_days=n if active_days is None else active_days,
        total_days=n if total_days is None else total_days,
        avg_gross_exposure=avg_gross_exposure,
        avg_net_return_per_trade_2x=avg_net_return_per_trade_2x,
    )


def test_version_is_0_3_3() -> None:
    assert __version__ == "0.3.5"


def test_replay_semantics_monthly_carry_forward_and_daily_entry_cohort() -> None:
    md = _make_market(n_days=60, n_syms=8)
    panel = prepare_market_panel(md)
    dates = sorted(md["date"].unique())
    # Sparse monthly rebalance (3 dates out of 60) -> periodic should auto-enable carry_forward=True, hold_days=1
    w_monthly = pd.DataFrame(
        [
            {"date": dates[0], "symbol": "000001.SZ", "weight": 0.5},
            {"date": dates[0], "symbol": "000002.SZ", "weight": 0.5},
            {"date": dates[20], "symbol": "000003.SZ", "weight": 0.5},
            {"date": dates[20], "symbol": "000004.SZ", "weight": 0.5},
            {"date": dates[40], "symbol": "000005.SZ", "weight": 0.5},
            {"date": dates[40], "symbol": "000006.SZ", "weight": 0.5},
        ]
    )
    card_monthly = StrategyCard(
        strategy_id="monthly_test",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec("default", {}, tranche_divisor=1),),
        hold_days=20,
    )
    eff_hd, carry_fwd = _resolve_replay_semantics(w_monthly, panel, card_monthly, False)
    assert eff_hd == 1
    assert carry_fwd is True

    # Dense daily entry-cohort with disjoint daily picks & hold_days=10 -> should expand hold_days=10
    rows = []
    for i, d in enumerate(dates):
        sym = f"0000{(i % 8) + 1:02d}.SZ"
        rows.append({"date": d, "symbol": sym, "weight": 1.0})
    w_cohort = pd.DataFrame(rows)
    card_cohort = StrategyCard(
        strategy_id="cohort_test",
        track="mid_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec("default", {}, tranche_divisor=1),),
        hold_days=10,
    )
    eff_hd2, carry_fwd2 = _resolve_replay_semantics(w_cohort, panel, card_cohort, False)
    assert eff_hd2 == 10
    assert carry_fwd2 is False


def test_replay_enforces_daily_single_stock_and_industry_risk_caps() -> None:
    md = _make_market(n_days=25, n_syms=8)
    dates = sorted(md["date"].unique())
    # Put 50% in stock 1 (Bank) and 50% in stock 5 (Bank) -> 100% Bank, 50% single-stock!
    w = pd.DataFrame(
        [{"date": d, "symbol": "000001.SZ", "weight": 0.50} for d in dates]
        + [{"date": d, "symbol": "000005.SZ", "weight": 0.50} for d in dates]
    )
    rep_uncapped = run_strategy_replay(
        w,
        md,
        ReplayConfig(
            max_single_stock_weight=0.10,
            max_industry_weight=0.15,
            enforce_risk_caps=False,
        ),
    )
    rep_capped = run_strategy_replay(
        w,
        md,
        ReplayConfig(
            max_single_stock_weight=0.10,
            max_industry_weight=0.15,
            enforce_risk_caps=True,
        ),
    )
    assert rep_uncapped.avg_gross_exposure > 0.90
    assert rep_capped.avg_gross_exposure <= 0.15 + 1e-6


def test_gate2_hard_gates_v033() -> None:
    dates = pd.bdate_range("2025-01-02", periods=100)
    ret = pd.Series(0.001, index=dates)
    card = StrategyCard(
        strategy_id="g2_test",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec("default", {}, tranche_divisor=1),),
    )

    # 1. Next-open decay > 25% when cagr_1x > 2% -> hard fail
    g2_decay = run_gate2(card=card, replay=_dummy_replay(dates=dates, daily_ret=ret, next_open_decay=0.35))
    assert not g2_decay.passed
    assert any("NEXT_OPEN_DECAY_EXCEEDED" in r for r in g2_decay.reasons)

    # 2. Execution lock rate > 15% -> hard fail
    g2_lock = run_gate2(card=card, replay=_dummy_replay(dates=dates, daily_ret=ret, blocked_buy_rate=0.22))
    assert not g2_lock.passed
    assert any("LIMIT_LOCK_EXECUTION_FAIL" in r for r in g2_lock.reasons)

    # 3. Periodic low activity / low gross exposure -> hard fail
    g2_idle = run_gate2(
        card=card,
        replay=_dummy_replay(dates=dates, daily_ret=ret, active_days=5, total_days=100, avg_gross_exposure=0.03),
    )
    assert not g2_idle.passed
    assert any("LOW_ACTIVITY_OR_EXPOSURE" in r for r in g2_idle.reasons)

    # 4. Event-pulse finite turnover cap (40x) and negative per-trade 2x net return -> hard fail
    ev_card = StrategyCard(
        strategy_id="ev_test",
        track="event_pulse",
        rebalance_type="event",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.15,
        signal_origin="non_factor",
        presets=(PresetSpec("default", {}),),
    )
    g2_ev = run_gate2(
        card=ev_card,
        replay=_dummy_replay(
            dates=dates,
            daily_ret=ret,
            ann_turnover_1way=55.0,
            avg_net_return_per_trade_2x=-0.002,
        ),
    )
    assert not g2_ev.passed
    assert any("TURNOVER_CAP_EXCEEDED" in r for r in g2_ev.reasons)
    assert any("EVENT_PULSE_2X_FRICTION_FAIL" in r for r in g2_ev.reasons)


def test_gate3_hard_gates_v033() -> None:
    # 1. Short history < 40 days -> INSUFFICIENT_HISTORY & pbo_cscv == 1.0
    short_dates = pd.bdate_range("2025-01-02", periods=25)
    g3_short = run_gate3(
        replay=_dummy_replay(dates=short_dates, daily_ret=pd.Series(0.001, index=short_dates)),
        pit_factors_5f=None,
        n_trials=1,
    )
    assert not g3_short.passed
    assert g3_short.pbo_cscv == 1.0
    assert any("INSUFFICIENT_HISTORY" in r for r in g3_short.reasons)

    # 2. Pure noise over 2 years -> fails DSR, NW t-stat, and Placebo p-value hard gates
    rng = np.random.default_rng(42)
    dates_2y = pd.bdate_range("2025-01-02", periods=480)
    noise = pd.Series(rng.normal(0.0, 0.01, size=len(dates_2y)), index=dates_2y)
    g3_noise = run_gate3(
        replay=_dummy_replay(dates=dates_2y, daily_ret=noise, excess_ret=noise),
        pit_factors_5f=None,
        n_trials=5,
    )
    assert not g3_noise.passed
    assert any("DSR_BELOW_THRESHOLD" in r for r in g3_noise.reasons)
    assert any("NW_ALPHA_TSTAT_FAIL" in r for r in g3_noise.reasons)
    assert any("PLACEBO_PVALUE_FAIL" in r for r in g3_noise.reasons)


def test_gate4_high_corr_redline_and_noise_floor(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2025-01-02", periods=250)
    base = pd.Series(rng.normal(0.0008, 0.010, size=len(dates)), index=dates)
    bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=pd.DataFrame({"base_sleeve": base}),
        pit_factors_5f=None,
        production_feeds_catalog=frozenset(),
        bundle_meta={},
        age_days=0.0,
        is_stale=False,
    )
    # Near-clone (corr > 0.99) with tiny delta_sharpe_fpe -> blocked by ORTHO_HIGH_CORR_REDUNDANT
    clone = base + rng.normal(0.0, 0.0002, size=len(dates))
    g4_clone = run_gate4(
        replay=_dummy_replay(dates=dates, daily_ret=clone),
        reference_bundle=bundle,
        ortho_scope="incremental",
    )
    assert not g4_clone.passed
    assert any("ORTHO_HIGH_CORR_REDUNDANT" in r for r in g4_clone.reasons)


def test_composite_benchmark_and_card_signal_semantics(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-02", periods=10)
    idx_dir = tmp_path / "market_data" / "daily" / "index_daily"
    idx_dir.mkdir(parents=True)
    rows = []
    p300, p500, p1000 = 100.0, 100.0, 100.0
    for d in dates:
        rows.append({"date": d, "symbol": "000300.SH", "close": p300})
        rows.append({"date": d, "symbol": "000905.SH", "close": p500})
        rows.append({"date": d, "symbol": "000852.SH", "close": p1000})
        p300 *= 1.01
        p500 *= 1.02
        p1000 *= 1.03
    pd.DataFrame(rows).to_parquet(idx_dir / "2025.parquet", index=False)

    r800 = load_qdata_benchmark_returns(tmp_path, "CSI800")
    r1800 = load_qdata_benchmark_returns(tmp_path, "ZZ1800")
    assert r800.iloc[1] == pytest.approx(0.5 * 0.01 + 0.5 * 0.02, abs=1e-9)
    assert r1800.iloc[1] == pytest.approx(0.5 * 0.01 + 0.3 * 0.02 + 0.2 * 0.03, abs=1e-9)

    card = load_strategy_card(
        {
            "strategy_id": "zz1800_sample_v1",
            "signal_semantics": "entry_cohort",
            "required_data_feeds": ["stock_daily"],
            "signal_origin": "non_factor",
            "max_portfolio_weight": 0.25,
            "presets": [{"name": "default", "tranche_divisor": 1, "params": {}}],
        }
    )
    assert card.signal_semantics == "entry_cohort"
    assert card.benchmark == "CSI1800"
    assert card.validate() == []
