"""Adversarial & edge-case tests for A-share execution locks, causality warmup, netting, and Gate 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
from strategy_evaluation.contracts.protocol import StrategyContext
from strategy_evaluation.execution.portfolio_netting import (
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import ReplayConfig, ReplayResult, run_strategy_replay
from strategy_evaluation.gates.gate1_contract_causality import run_gate1
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import (
    _block_placebo_pvalue,
    _deflated_sharpe_blp,
    run_gate3,
)


def _mini_market(n_days: int = 20, n_syms: int = 4) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rows = []
    for s_idx in range(n_syms):
        sym = f"00000{s_idx + 1}.SZ"
        px = 10.0 + s_idx
        for d in dates:
            px *= 1.002
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": px,
                    "close": px,
                    "vwap": px,
                    "industry": f"IND_{s_idx % 2}",
                    "adv20": 100_000_000.0,
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                }
            )
    return pd.DataFrame(rows)


def test_replay_limit_up_blocks_buy_and_counts_event() -> None:
    md = _mini_market(n_days=10, n_syms=2)
    dates = sorted(md["date"].unique())
    # Day 1: 000001.SZ hits limit-up so T=0 signal cannot execute on T+1=Day 1
    md.loc[(md["date"] == dates[1]) & (md["symbol"] == "000001.SZ"), "is_limit_up"] = True

    weights = pd.DataFrame(
        [
            {"date": dates[0], "symbol": "000001.SZ", "weight": 0.50},
            {"date": dates[1], "symbol": "000001.SZ", "weight": 0.50},
        ]
    )
    res = run_strategy_replay(weights, md)
    assert res.blocked_buy_events >= 1


def test_replay_suspension_and_limit_down_lock_sell() -> None:
    md = _mini_market(n_days=10, n_syms=2)
    dates = sorted(md["date"].unique())
    # Hold on Day 1 (signal Day 0), try to exit on Day 2 (signal Day 1), but suspended on Day 2 & limit-down Day 3
    md.loc[(md["date"] == dates[2]) & (md["symbol"] == "000001.SZ"), "is_suspended"] = True
    md.loc[(md["date"] == dates[3]) & (md["symbol"] == "000001.SZ"), "is_limit_down"] = True

    weights = pd.DataFrame(
        [
            {"date": dates[0], "symbol": "000001.SZ", "weight": 0.50},
            {"date": dates[1], "symbol": "000002.SZ", "weight": 0.50},
            {"date": dates[2], "symbol": "000002.SZ", "weight": 0.50},
            {"date": dates[3], "symbol": "000002.SZ", "weight": 0.50},
        ]
    )
    res = run_strategy_replay(weights, md)
    assert res.locked_sell_events >= 2


def test_replay_rejects_duplicate_market_data_rows() -> None:
    md = _mini_market(n_days=5, n_syms=2)
    dup_md = pd.concat([md, md.iloc[[0]]], ignore_index=True)
    weights = pd.DataFrame([{"date": md["date"].iloc[0], "symbol": "000001.SZ", "weight": 0.5}])
    with pytest.raises(ValueError, match="duplicate"):
        run_strategy_replay(weights, dup_md)


def test_replay_and_gate2_flag_illiquid_adv20_share() -> None:
    md = _mini_market(n_days=15, n_syms=4)
    # Make 000001.SZ illiquid (< 30M ADV20)
    md.loc[md["symbol"] == "000001.SZ", "adv20"] = 5_000_000.0
    dates = sorted(md["date"].unique())
    weights = pd.DataFrame(
        [{"date": d, "symbol": "000001.SZ", "weight": 0.50} for d in dates]
        + [{"date": d, "symbol": "000002.SZ", "weight": 0.50} for d in dates]
    )
    replay = run_strategy_replay(weights, md, ReplayConfig(min_adv20_cny=30_000_000.0))
    assert replay.illiquid_weight_share == pytest.approx(0.50, abs=0.05)

    card = StrategyCard(
        strategy_id="illiq_test",
        family_id="illiq_fam",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.30,
        presets=(PresetSpec("base", {}),),
    )
    g2 = run_gate2(card=card, replay=replay)
    assert g2.illiquid_weight_share > 0.10
    assert not g2.passed
    assert any("ILLIQUID_WEIGHT_EXCEEDED" in r for r in g2.reasons)


def test_gate1_rolling_warmup_passes_and_lookahead_after_warmup_fails() -> None:
    dates = pd.bdate_range("2022-01-03", periods=140)
    rng = np.random.default_rng(11)
    rows = []
    for s_idx in range(10):
        px = 15.0 + s_idx
        for d in dates:
            px = max(2.0, px * (1.0 + float(rng.normal(0.0002, 0.015))))
            rows.append({"date": d, "symbol": f"0000{s_idx + 1:02d}.SZ", "close": px})
    md = pd.DataFrame(rows)

    card = StrategyCard(
        strategy_id="warmup_strategy",
        family_id="warmup_fam",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.30,
        signal_origin="non_factor",
        presets=(PresetSpec("base", {"lookback": 40}, tranche_divisor=1),),
    )

    def causal_warmup_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["symbol", "date"])
        lb = int(ctx.preset_params.get("lookback", 40))
        df["mom"] = df.groupby("symbol")["close"].pct_change(lb)
        valid = df.dropna(subset=["mom"])
        out = []
        for dt, grp in valid.groupby("date"):
            top = grp.nlargest(4, "mom")
            for sym in top["symbol"]:
                out.append({"date": dt, "symbol": sym, "weight": 0.25})
        return pd.DataFrame(out)

    def leaky_after_warmup_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["symbol", "date"])
        # Warmup 40d, but uses future close.shift(-3) to rank!
        df["mom"] = df.groupby("symbol")["close"].pct_change(40)
        df["future_ret"] = df.groupby("symbol")["close"].shift(-3) / df["close"] - 1.0
        valid = df.dropna(subset=["mom"])
        out = []
        for dt, grp in valid.groupby("date"):
            score = grp["future_ret"].fillna(0.0)
            top = grp.loc[score.nlargest(4).index]
            for sym in top["symbol"]:
                out.append({"date": dt, "symbol": sym, "weight": 0.25})
        return pd.DataFrame(out)

    w_causal = causal_warmup_builder(StrategyContext(market_data=md, as_of=None, preset_params={"lookback": 40}, card=card))
    g1_ok = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=w_causal,
        market_data=md,
        mode="entrypoint",
        builder=causal_warmup_builder,
    )
    assert g1_ok.passed, f"Causal 40d warmup strategy should pass Gate 1, got {g1_ok.reasons}"

    w_leaky = leaky_after_warmup_builder(StrategyContext(market_data=md, as_of=None, preset_params={"lookback": 40}, card=card))
    g1_bad = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=w_leaky,
        market_data=md,
        mode="entrypoint",
        builder=leaky_after_warmup_builder,
    )
    assert not g1_bad.passed
    assert any("LOOKAHEAD_LEAKAGE" in r for r in g1_bad.reasons)


def test_portfolio_netting_enforces_no_leverage_under_max_cap() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    # Disjoint holdings where each sleeve allocates 0.80 -> max_cap without gross cap would be 1.60!
    w1 = pd.DataFrame([{"date": d, "symbol": f"00000{i}.SZ", "weight": 0.20} for d in dates for i in range(1, 5)])
    w2 = pd.DataFrame([{"date": d, "symbol": f"00000{i}.SZ", "weight": 0.20} for d in dates for i in range(5, 9)])
    res = combine_sleeve_weights(
        [
            PortfolioSleeveInput("s1", "base", 1.0, w1),
            PortfolioSleeveInput("s2", "base", 1.0, w2),
        ],
        overlay=PortfolioOverlay(
            max_single_stock_weight=0.25,
            max_industry_weight=1.0,
            overlap_policy="max_cap",
        ),
    )
    assert res.max_gross_exposure_observed <= 1.0 + 1e-9
    day_sums = res.combined_weights.groupby("date")["weight"].sum()
    assert (day_sums <= 1.0 + 1e-9).all()


def test_gate3_blp_dsr_monotonic_trials_and_skew_penalty() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2020-01-02", periods=500)
    gauss = pd.Series(rng.normal(0.0008, 0.008, size=500), index=dates)

    dsr_1 = _deflated_sharpe_blp(gauss, n_trials=1)
    dsr_5 = _deflated_sharpe_blp(gauss, n_trials=5)
    dsr_50 = _deflated_sharpe_blp(gauss, n_trials=50)
    assert dsr_1 > dsr_5 > dsr_50

    # Construct negatively skewed / fat-tailed series with identical mean & std
    neg_skew = gauss.copy()
    neg_skew.iloc[:15] = -0.04
    neg_skew = (neg_skew - neg_skew.mean()) / neg_skew.std(ddof=1) * gauss.std(ddof=1) + gauss.mean()
    assert _deflated_sharpe_blp(neg_skew, n_trials=5) < _deflated_sharpe_blp(gauss, n_trials=5)


def test_gate3_placebo_and_crisis_2024q1_warning() -> None:
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2022-01-03", periods=600)
    alpha_ret = pd.Series(rng.normal(0.0020, 0.006, size=len(dates)), index=dates)
    noise_ret = pd.Series(rng.normal(0.0, 0.008, size=len(dates)), index=dates)

    p_alpha = _block_placebo_pvalue(alpha_ret)
    p_noise = _block_placebo_pvalue(noise_ret)
    assert p_alpha <= 0.05
    assert p_noise > 0.05

    # Inject a >20% drawdown in 2024Q1 into daily_returns_1x
    daily_1x = alpha_ret.copy()
    q1_mask = (daily_1x.index >= "2024-01-02") & (daily_1x.index <= "2024-02-08")
    daily_1x.loc[q1_mask] = -0.015

    dummy_replay = ReplayResult(
        daily_returns_1x=daily_1x,
        daily_returns_2x=daily_1x - 0.0001,
        daily_returns_next_open=daily_1x,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=alpha_ret,
        excess_returns_2x=alpha_ret,
        ann_turnover_1way=1.0,
        cagr_1x=0.10,
        excess_cagr_1x=0.10,
        excess_cagr_2x=0.09,
        sharpe_1x=1.5,
        max_drawdown_1x=0.25,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g3 = run_gate3(replay=dummy_replay, pit_factors_5f=None, n_trials=1)
    assert "2024Q1_microcap" in g3.crisis_mdds
    assert g3.crisis_mdds["2024Q1_microcap"] > 0.15
    assert not g3.passed
    assert any("CRISIS_2024Q1_MDD_FAIL" in r for r in g3.reasons)
