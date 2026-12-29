"""Post-freeze deep correctness audit & regression suite (Rounds 1-3 + 10 counterexamples)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts.card import PresetSpec, StrategyCard, compute_logic_sha256
from strategy_evaluation.contracts.protocol import StrategyContext, compute_weights_sha256
from strategy_evaluation.data.qdata_lake import load_qdata_table
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    ReplayResult,
    _apply_a_share_execution_locks,
    _cagr,
    _max_dd,
    _sharpe,
    run_strategy_replay,
)
from strategy_evaluation.execution.sizing import board_lot_rule, round_buy_shares
from strategy_evaluation.gates.gate1_contract_causality import run_gate1
from strategy_evaluation.gates.gate3_overfit_alpha import (
    _cscv_pbo_proxy,
    _deflated_sharpe_blp,
    _newey_west_alpha,
    run_gate3,
)
from strategy_evaluation.gates.gate4_orthogonality import _multivariate_span_corr, run_gate4
from strategy_evaluation.gates.runner import evaluate_strategy
from strategy_evaluation.passport.schema import (
    STRATEGY_PASSPORT_SCHEMA,
    compute_passport_sha256,
    verify_strategy_passport,
)


def _make_panel(n_days: int = 120, n_syms: int = 12, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-03", periods=n_days, freq="B")
    rows = []
    for i in range(n_syms):
        sym = f"{600000 + i:06d}.SH"
        ind = f"IND_{i % 4}"
        # Give first 4 symbols positive causal momentum drift, rest neutral
        drift = 0.0012 if i < 4 else -0.0002
        rets = rng.normal(drift, 0.012, size=n_days)
        close = 12.0 * np.cumprod(1.0 + rets)
        open_px = close * rng.uniform(0.996, 1.004, size=n_days)
        vwap_px = close * rng.uniform(0.998, 1.002, size=n_days)
        for t, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": float(open_px[t]),
                    "high": float(max(open_px[t], close[t]) * 1.01),
                    "low": float(min(open_px[t], close[t]) * 0.99),
                    "close": float(close[t]),
                    "vwap": float(vwap_px[t]),
                    "raw_close": float(close[t]),
                    "volume": 2_000_000.0,
                    "adv20": 80_000_000.0,
                    "industry": ind,
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                }
            )
    return pd.DataFrame(rows)


def _make_card(sid: str = "audit_strat", track: str = "low_freq") -> StrategyCard:
    return StrategyCard(
        strategy_id=sid,
        track=track,
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        max_single_stock_weight=0.10,
        max_industry_weight=0.40,
        signal_origin="non_factor",
        presets=(PresetSpec(name="default", params={"top_k": 5}, tranche_divisor=1),),
    )


def _causal_momentum_builder(ctx: StrategyContext) -> pd.DataFrame:
    df = ctx.market_data.sort_values(["symbol", "date"]).copy()
    df["mom"] = df.groupby("symbol", sort=False)["close"].pct_change(5)
    df = df.dropna(subset=["mom"])
    top_k = int(ctx.preset_params.get("top_k", 5))
    rows = []
    for d, grp in df.groupby("date", sort=True):
        picks = grp.sort_values(["mom", "symbol"], ascending=[False, True]).head(top_k)
        w = min(0.08, 0.90 / max(len(picks), 1))
        for sym in picks["symbol"]:
            rows.append({"date": d, "symbol": sym, "weight": w})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Round 1: Gate 1 Causality & Execution Simulation
# ---------------------------------------------------------------------------


def test_r1_gate1_catches_all_lookahead_and_state_vectors() -> None:
    md = _make_panel(n_days=90, n_syms=10)
    card = _make_card("causality_probe")
    preset = card.presets[0]

    # 1) Early-window bfill() strictly before 20% cutoff
    md_early_na = md.copy()
    dates = sorted(md_early_na["date"].unique())
    md_early_na["feat"] = md_early_na["close"]
    md_early_na.loc[md_early_na["date"].isin(dates[:6]), "feat"] = np.nan

    def early_bfill_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df["feat_fill"] = df.groupby("symbol", sort=False)["feat"].bfill()
        df["sig"] = df["feat_fill"].fillna(0.0)
        rows = []
        for d, grp in df.groupby("date", sort=True):
            picks = grp.sort_values(["sig", "symbol"], ascending=[False, True]).head(4)
            for sym in picks["symbol"]:
                rows.append({"date": d, "symbol": sym, "weight": 0.08})
        return pd.DataFrame(rows)

    w_bf = early_bfill_builder(StrategyContext(md_early_na.copy(), None, dict(preset.params), card, 0))
    g1_bf = run_gate1(card=card, preset=preset, weights_df=w_bf, market_data=md_early_na, mode="entrypoint", builder=early_bfill_builder)
    assert not g1_bf.passed
    assert any("LOOKAHEAD" in r for r in g1_bf.reasons)

    # 2) Centered rolling window
    def centered_rolling_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df["cma"] = df.groupby("symbol", sort=False)["close"].transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
        rows = []
        for d, grp in df.groupby("date", sort=True):
            picks = grp.sort_values(["cma", "symbol"], ascending=[False, True]).head(4)
            for sym in picks["symbol"]:
                rows.append({"date": d, "symbol": sym, "weight": 0.08})
        return pd.DataFrame(rows)

    w_cr = centered_rolling_builder(StrategyContext(md.copy(), None, dict(preset.params), card, 0))
    g1_cr = run_gate1(card=card, preset=preset, weights_df=w_cr, market_data=md, mode="entrypoint", builder=centered_rolling_builder)
    assert not g1_cr.passed

    # 3) Full-sample z-score standardization
    def full_sample_zscore_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df["z"] = df.groupby("symbol", sort=False)["close"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        rows = []
        for d, grp in df.groupby("date", sort=True):
            picks = grp.sort_values(["z", "symbol"], ascending=[False, True]).head(4)
            for sym in picks["symbol"]:
                rows.append({"date": d, "symbol": sym, "weight": 0.08})
        return pd.DataFrame(rows)

    w_zs = full_sample_zscore_builder(StrategyContext(md.copy(), None, dict(preset.params), card, 0))
    g1_zs = run_gate1(card=card, preset=preset, weights_df=w_zs, market_data=md, mode="entrypoint", builder=full_sample_zscore_builder)
    assert not g1_zs.passed

    # 4) Cross-call state pollution triggered only when called with varying truncated datasets
    seen_lengths: set[int] = set()

    def cross_call_polluted_builder(ctx: StrategyContext) -> pd.DataFrame:
        seen_lengths.add(len(ctx.market_data))
        base = _causal_momentum_builder(ctx)
        if len(seen_lengths) > 2:
            # Polluted state alters weights on subsequent full call
            base = base.copy()
            base["weight"] = base["weight"] * 0.5
        return base

    w_cp = cross_call_polluted_builder(StrategyContext(md.copy(), None, dict(preset.params), card, 0))
    g1_cp = run_gate1(card=card, preset=preset, weights_df=w_cp, market_data=md, mode="entrypoint", builder=cross_call_polluted_builder)
    assert not g1_cp.passed
    assert any("STATEFUL_CROSS_CALL_POLLUTION" in r or "LOOKAHEAD" in r for r in g1_cp.reasons)


def test_r1_multi_random_cutoff_differential_causal_strategy() -> None:
    """Differential test across 10 random cutoffs verifies pre-cutoff weights are 100% invariant."""
    md = _make_panel(n_days=100, n_syms=10)
    card = _make_card("causal_diff")
    preset = card.presets[0]
    full_w = _causal_momentum_builder(StrategyContext(md.copy(), None, dict(preset.params), card, 0))
    dates = sorted(full_w["date"].unique())
    rng = np.random.default_rng(777)
    cutoffs = sorted(rng.choice(dates[10:-2], size=10, replace=False))
    for cut in cutoffs:
        ts_cut = pd.Timestamp(cut)
        trunc_md = md[md["date"] <= ts_cut].copy()
        trunc_w = _causal_momentum_builder(StrategyContext(trunc_md, ts_cut, dict(preset.params), card, 0))
        lhs = full_w[full_w["date"] <= ts_cut].reset_index(drop=True)
        rhs = trunc_w[trunc_w["date"] <= ts_cut].reset_index(drop=True)
        assert compute_weights_sha256(lhs) == compute_weights_sha256(rhs)


def test_r1_pit_ann_date_vs_report_period_and_date_shift(tmp_path: Path) -> None:
    """Verify qdata PIT filters strictly by ann_date <= as_of (not report end_date), and Gate 1 date-shift preserves PIT columns."""
    tbl = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "end_date": "2023-12-31", "ann_date": "2024-03-20", "roe": 0.15},
            {"symbol": "000001.SZ", "end_date": "2023-09-30", "ann_date": "2023-10-25", "roe": 0.12},
        ]
    )
    (tmp_path / "market_data" / "quarterly").mkdir(parents=True)
    tbl.to_parquet(tmp_path / "market_data" / "quarterly" / "fina_indicator.parquet", index=False)
    pit_feb = load_qdata_table(tmp_path, "fina_indicator", as_of="2024-02-01")
    assert len(pit_feb) == 1
    assert float(pit_feb["roe"].iloc[0]) == pytest.approx(0.12)

    # Also verify a causal builder comparing ann_date <= date passes Gate 1 date-shift probe
    md = _make_panel(n_days=50, n_syms=6)
    md["ann_date"] = md["date"] - pd.Timedelta(days=10)
    card = _make_card("pit_aware")
    preset = card.presets[0]

    def pit_aware_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df = df[(df["date"] - df["ann_date"]).dt.days <= 30]
        return _causal_momentum_builder(StrategyContext(df, ctx.as_of, ctx.preset_params, ctx.card, ctx.seed))

    w = pit_aware_builder(StrategyContext(md.copy(), None, dict(preset.params), card, 0))
    g1 = run_gate1(card=card, preset=preset, weights_df=w, market_data=md, mode="entrypoint", builder=pit_aware_builder)
    assert g1.passed, f"PIT-aware causal builder falsely rejected: {g1.reasons}"


def test_r1_execution_sell_lock_preserved_with_limit_down_buy() -> None:
    """R1-1 regression: buying stock B at limit-down while stock A is suspended sell-locked must NEVER sell stock A."""
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    desired = pd.DataFrame([[0.60, 0.0], [0.0, 0.60], [0.0, 0.60]], index=dates, columns=["A", "B"])
    susp = pd.DataFrame([[False, False], [True, False], [False, False]], index=dates, columns=["A", "B"])
    lup = pd.DataFrame([[False, False], [False, False], [False, False]], index=dates, columns=["A", "B"])
    ldn = pd.DataFrame([[False, False], [False, True], [False, False]], index=dates, columns=["A", "B"])
    actual, _, locked_sells, _, _ = _apply_a_share_execution_locks(desired, susp, lup, ldn)
    assert locked_sells == 1
    assert actual.iloc[1]["A"] == pytest.approx(0.60, abs=1e-12)
    assert actual.iloc[1]["B"] == pytest.approx(0.40, abs=1e-12)
    assert actual.iloc[1].sum() <= 1.0 + 1e-12


def test_r1_execution_zero_volume_bar_blocked_without_is_suspended() -> None:
    """R1-2 regression: zero-volume bars without explicit is_suspended column must be blocked as untradable."""
    md = pd.DataFrame(
        [
            {"date": "2024-01-02", "symbol": "000001.SZ", "open": 10.0, "close": 10.0, "vwap": 10.0, "volume": 1000.0},
            {"date": "2024-01-03", "symbol": "000001.SZ", "open": 10.0, "close": 10.0, "vwap": 10.0, "volume": 0.0},
            {"date": "2024-01-04", "symbol": "000001.SZ", "open": 11.0, "close": 11.0, "vwap": 11.0, "volume": 1000.0},
        ]
    )
    w = pd.DataFrame([{"date": "2024-01-02", "symbol": "000001.SZ", "weight": 0.05}])
    res = run_strategy_replay(w, md, ReplayConfig(enforce_risk_caps=False))
    assert res.blocked_buy_events == 1
    assert res.active_days == 0
    assert (res.daily_returns_1x == 0.0).all()


def test_r1_hand_computed_account_reconciliation_and_sizing() -> None:
    """Independent hand-computed daily account reconciliation for 1x/2x/next_open, asymmetric costs, and board lots."""
    md = pd.DataFrame(
        [
            {"date": "2024-01-02", "symbol": "000001.SZ", "open": 10.0, "close": 10.0, "vwap": 10.0, "volume": 1000.0},
            {"date": "2024-01-03", "symbol": "000001.SZ", "open": 10.0, "close": 10.0, "vwap": 10.0, "volume": 1000.0},
            {"date": "2024-01-04", "symbol": "000001.SZ", "open": 11.0, "close": 11.0, "vwap": 10.5, "volume": 1000.0},
            {"date": "2024-01-05", "symbol": "000001.SZ", "open": 12.1, "close": 12.1, "vwap": 11.55, "volume": 1000.0},
        ]
    )
    w = pd.DataFrame(
        [
            {"date": "2024-01-02", "symbol": "000001.SZ", "weight": 0.50},
            {"date": "2024-01-03", "symbol": "000001.SZ", "weight": 0.50},
        ]
    )
    cfg = ReplayConfig(commission_rate=0.001, stamp_duty_rate=0.002, slippage_bps=10.0, enforce_risk_caps=False)
    res = run_strategy_replay(w, md, cfg)
    buy_cost = 0.50 * (0.001 + 0.001)
    sell_cost = 0.50 * (0.001 + 0.002 + 0.001)
    np.testing.assert_allclose(res.daily_returns_1x.to_numpy(), [-buy_cost, 0.025, 0.05 - sell_cost], atol=1e-12)
    np.testing.assert_allclose(res.daily_returns_2x.to_numpy(), [-2 * buy_cost, 0.025, 0.05 - 2 * sell_cost], atol=1e-12)
    np.testing.assert_allclose(res.daily_returns_next_open.to_numpy(), [-buy_cost, 0.05, 0.05 - sell_cost], atol=1e-12)

    # Board lot rules: Main 100/100, STAR 200/1, BSE 100/1
    assert board_lot_rule("000001.SZ").min_shares == 100
    assert board_lot_rule("688001.SH").min_shares == 200
    assert board_lot_rule("430047.BJ").min_shares == 100
    assert round_buy_shares("000001.SZ", 2500.0, 10.0) == (200, None)
    assert round_buy_shares("688001.SH", 2550.0, 10.0) == (255, None)
    assert round_buy_shares("688001.SH", 1990.0, 10.0) == (0, "LOT_TOO_SMALL")


# ---------------------------------------------------------------------------
# Round 2: Statistics, Overfitting (Gate 3) & Orthogonality (Gate 4)
# ---------------------------------------------------------------------------


def test_r2_gate3_independent_math_and_nonfinite_fail_closed() -> None:
    rng = np.random.default_rng(42)
    n = 260
    idx = pd.date_range("2023-01-03", periods=n, freq="B")
    f1 = rng.normal(0.0, 0.01, size=n)
    y = pd.Series(0.0008 + 0.4 * f1 + rng.normal(0.0, 0.005, size=n), index=idx)
    fdf = pd.DataFrame({"mkt": f1}, index=idx)

    # Independent CAGR, Sharpe, MDD (including first-day loss)
    assert _cagr(y) == pytest.approx(float(np.prod(1.0 + y.to_numpy()) ** (252.0 / n) - 1.0), rel=1e-10)
    assert _sharpe(y) == pytest.approx(float(y.mean() / y.std(ddof=1) * np.sqrt(252.0)), rel=1e-10)
    first_loss = pd.Series([-0.15, 0.05, -0.02], index=idx[:3])
    assert _max_dd(first_loss) == pytest.approx(0.15, abs=1e-12)

    # Independent Newey-West alpha & t-stat
    X = np.column_stack([np.ones(n), f1])
    beta = np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0]
    e = y.to_numpy() - X @ beta
    L = 5
    S = sum(np.outer(X[t] * e[t], X[t] * e[t]) for t in range(n))
    for lag in range(1, L + 1):
        wt = 1.0 - lag / (L + 1.0)
        G = sum(np.outer(X[t] * e[t], X[t - lag] * e[t - lag]) for t in range(lag, n))
        S = S + wt * (G + G.T)
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    got_a, got_t = _newey_west_alpha(y, fdf, max_lag=L)
    assert got_a == pytest.approx(float(beta[0] * 252.0), rel=1e-10)
    assert got_t == pytest.approx(float(beta[0] / np.sqrt(V[0, 0])), rel=1e-10)

    # Multi-trial DSR monotonicity
    dsr_1 = _deflated_sharpe_blp(y, n_trials=1)
    dsr_20 = _deflated_sharpe_blp(y, n_trials=20)
    dsr_200 = _deflated_sharpe_blp(y, n_trials=200)
    assert dsr_1 >= dsr_20 >= dsr_200

    # All-zero, constant, and +/-inf inputs fail closed
    zeros = pd.Series(0.0, index=idx)
    consts = pd.Series(0.001, index=idx)
    assert _cscv_pbo_proxy(zeros) == 1.0
    assert _deflated_sharpe_blp(consts, n_trials=1) == 0.0
    inf_y = y.copy()
    inf_y.iloc[10] = np.inf
    rep_inf = ReplayResult(
        daily_returns_1x=inf_y,
        daily_returns_2x=inf_y,
        daily_returns_next_open=inf_y,
        benchmark_returns=zeros,
        excess_returns_1x=inf_y,
        excess_returns_2x=inf_y,
        ann_turnover_1way=1.0,
        cagr_1x=0.1,
        excess_cagr_1x=0.1,
        excess_cagr_2x=0.1,
        sharpe_1x=1.0,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g3_inf = run_gate3(replay=rep_inf, pit_factors_5f=fdf, pbo_cap=1.0)
    assert not g3_inf.passed
    assert any("NON_FINITE_GATE3_METRIC" in r for r in g3_inf.reasons)


def test_r2_gate4_column_order_invariance_and_missing_data_corr() -> None:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2023-01-03", periods=100, freq="B")
    e1 = pd.Series(rng.normal(0.0004, 0.01, size=100), index=idx)
    e2 = pd.Series(rng.normal(0.0004, 0.01, size=100), index=idx)
    e3 = pd.Series(rng.normal(0.0004, 0.01, size=100), index=idx)
    # Give e2 and e3 identical overlap counts (40 rows) to trigger tie-breaking in _multivariate_span_corr
    e2.iloc[:60] = np.nan
    e3.iloc[40:] = np.nan
    cand = 0.5 * e1 + 0.5 * e2.fillna(0.0) + pd.Series(rng.normal(0.0, 0.002, size=100), index=idx)
    df_a = pd.DataFrame({"e1": e1, "e2": e2, "e3": e3})
    df_b = pd.DataFrame({"e3": e3, "e2": e2, "e1": e1})
    assert _multivariate_span_corr(cand, df_a) == pytest.approx(_multivariate_span_corr(cand, df_b), abs=1e-12)


# ---------------------------------------------------------------------------
# Round 3: Passport Contract & 10 Synthetic Counterexample Strategies
# ---------------------------------------------------------------------------


def test_r3_passport_verifier_blocks_contradictory_preset_reasons_and_logic_change(tmp_path: Path) -> None:
    w_df = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.08]})
    w_path = tmp_path / "w.parquet"
    w_df.to_parquet(w_path, index=False)
    w_sha = compute_weights_sha256(w_df)
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)

    base = {
        "schema_version": STRATEGY_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "mode": "entrypoint",
        "strategy_id": "s_ok",
        "family_id": "fam_ok",
        "track": "low_freq",
        "logic_sha256": "a" * 64,
        "issued_at": (now - timedelta(days=1)).isoformat(),
        "expires_at": (now + timedelta(days=30)).isoformat(),
        "approved_presets": ["p1"],
        "rejected_presets": {},
        "preset_results": {
            "p1": {
                "preset": "p1",
                "passed": True,
                "weights_path": "w.parquet",
                "weights_sha256": w_sha,
                "reasons": ["GATE3_PBO_EXCEEDED"],  # Contradiction!
            }
        },
        "reasons": [],
    }
    base["passport_sha256"] = compute_passport_sha256(base)
    p_file = tmp_path / "contradict_passport.json"
    p_file.write_text(json.dumps(base), encoding="utf-8")
    ver = verify_strategy_passport(p_file, verify_weights=True, now=now)
    assert not ver.valid
    assert any("non-empty or non-list reasons" in e for e in ver.errors)

    # Fix reasons -> valid, then check expected_logic_sha256 invalidates after logic change
    base["preset_results"]["p1"]["reasons"] = []
    base["passport_sha256"] = compute_passport_sha256(base)
    p_file.write_text(json.dumps(base), encoding="utf-8")
    assert verify_strategy_passport(p_file, verify_weights=True, now=now, expected_logic_sha256="a" * 64).valid
    ver_chg = verify_strategy_passport(p_file, verify_weights=True, now=now, expected_logic_sha256="b" * 64)
    assert not ver_chg.valid
    assert any("PASSPORT_LOGIC_MISMATCH" in e for e in ver_chg.errors)


def test_r3_ten_synthetic_counterexample_strategies(tmp_path: Path) -> None:
    """Validate all 10 required synthetic counterexample strategies against formal SE contracts."""
    md = _make_panel(n_days=140, n_syms=12, seed=101)
    dates = sorted(md["date"].unique())
    rng_b = np.random.default_rng(55)
    live_eng = pd.DataFrame(
        {"live_a": rng_b.normal(0.0002, 0.01, size=len(dates))},
        index=pd.DatetimeIndex(dates),
    )
    pit_5f = pd.DataFrame({"mkt": rng_b.normal(0.0, 0.01, size=len(dates))}, index=pd.DatetimeIndex(dates))
    bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=live_eng,
        pit_factors_5f=pit_5f,
        production_feeds_catalog=frozenset({"stock_daily"}),
        bundle_meta={"bundle_version": "audit_v1"},
        age_days=1,
        is_stale=False,
    )

    # 1. Pure random strategy (unseeded -> MUST fail Gate 1 NON_DETERMINISTIC; seeded -> deterministic Gate 1 PASS)
    def unseeded_random_builder(ctx: StrategyContext) -> pd.DataFrame:
        syms = sorted(ctx.market_data["symbol"].unique())
        rows = []
        for d in sorted(ctx.market_data["date"].unique()):
            chosen = np.random.choice(syms, size=4, replace=False)
            for s in chosen:
                rows.append({"date": d, "symbol": s, "weight": 0.08})
        return pd.DataFrame(rows)

    pp1 = evaluate_strategy(
        card=_make_card("ce1_random_unseeded"),
        market_data=md,
        mode="entrypoint",
        builder=unseeded_random_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce1",
        ledger_path=tmp_path / "ledger1.jsonl",
    )
    assert pp1.verdict == "REJECT"
    assert any("NON_DETERMINISTIC" in r for r in pp1.reasons)

    # 2. Explicit future lookahead strategy -> MUST fail Gate 1
    def lookahead_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df["fwd"] = df.groupby("symbol", sort=False)["close"].shift(-1) / df["close"] - 1.0
        rows = []
        for d, grp in df.dropna(subset=["fwd"]).groupby("date", sort=True):
            for s in grp.sort_values("fwd", ascending=False).head(4)["symbol"]:
                rows.append({"date": d, "symbol": s, "weight": 0.08})
        return pd.DataFrame(rows)

    pp2 = evaluate_strategy(
        card=_make_card("ce2_lookahead"),
        market_data=md,
        mode="entrypoint",
        builder=lookahead_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce2",
        ledger_path=tmp_path / "ledger2.jsonl",
    )
    assert pp2.verdict == "REJECT"
    assert any("LOOKAHEAD" in r for r in pp2.reasons)

    # 3. All-cash strategy -> MUST fail Gate 1 (empty/all-zero weights)
    def all_cash_builder(ctx: StrategyContext) -> pd.DataFrame:
        return pd.DataFrame(columns=["date", "symbol", "weight"])

    pp3 = evaluate_strategy(
        card=_make_card("ce3_all_cash"),
        market_data=md,
        mode="entrypoint",
        builder=all_cash_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce3",
        ledger_path=tmp_path / "ledger3.jsonl",
    )
    assert pp3.verdict == "REJECT"

    # 4. High-frequency turnover, net-losing after 2x friction -> MUST fail Gate 2
    def high_turnover_builder(ctx: StrategyContext) -> pd.DataFrame:
        syms = sorted(ctx.market_data["symbol"].unique())
        rows = []
        for i, d in enumerate(sorted(ctx.market_data["date"].unique())):
            picks = syms[:5] if i % 2 == 0 else syms[5:10]
            for s in picks:
                rows.append({"date": d, "symbol": s, "weight": 0.09})
        return pd.DataFrame(rows)

    pp4 = evaluate_strategy(
        card=_make_card("ce4_high_turnover", track="low_freq"),
        market_data=md,
        mode="entrypoint",
        builder=high_turnover_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce4",
        ledger_path=tmp_path / "ledger4.jsonl",
    )
    assert pp4.verdict == "REJECT"
    assert any("TURNOVER_CAP_EXCEEDED" in r or "STRESS_2X_COST_FAIL" in r for r in pp4.reasons)

    # 5. High-return but ultra-short sample (< 40 days) -> MUST fail Gate 3 INSUFFICIENT_HISTORY
    md_short = _make_panel(n_days=25, n_syms=10, seed=202)
    pp5 = evaluate_strategy(
        card=_make_card("ce5_short_sample"),
        market_data=md_short,
        mode="entrypoint",
        builder=_causal_momentum_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce5",
        ledger_path=tmp_path / "ledger5.jsonl",
    )
    assert pp5.verdict == "REJECT"
    assert any("INSUFFICIENT_HISTORY" in r for r in pp5.reasons)

    # 6. Heavy untradable / limit-up-locked orders -> MUST fail Gate 2 LIMIT_LOCK_EXECUTION_FAIL
    md_locked = md.copy()
    md_locked["is_limit_up"] = True
    pp6 = evaluate_strategy(
        card=_make_card("ce6_locked_orders"),
        market_data=md_locked,
        mode="entrypoint",
        builder=_causal_momentum_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce6",
        ledger_path=tmp_path / "ledger6.jsonl",
    )
    assert pp6.verdict == "REJECT"
    assert any("LIMIT_LOCK_EXECUTION_FAIL" in r or "LOT_SIZING" in r for r in pp6.reasons)

    # 7. Exact duplicate of existing live engine -> MUST fail Gate 4 ORTHO_HIGH_CORR_REDUNDANT
    w_base = _causal_momentum_builder(StrategyContext(md.copy(), None, {"top_k": 5}, _make_card("ce7_dup"), 0))
    rep_base = run_strategy_replay(w_base, md, ReplayConfig(max_single_stock_weight=0.10, max_industry_weight=0.40))
    dup_bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=pd.DataFrame({"existing_clone": rep_base.daily_returns_1x}),
        pit_factors_5f=pit_5f,
        production_feeds_catalog=frozenset({"stock_daily"}),
        bundle_meta={"bundle_version": "dup_v1"},
        age_days=1,
        is_stale=False,
    )
    g4_dup = run_gate4(replay=rep_base, reference_bundle=dup_bundle, ortho_scope="incremental")
    assert not g4_dup.passed
    assert any("ORTHO_HIGH_CORR_REDUNDANT" in r or "ORTHO_REDUNDANT" in r for r in g4_dup.reasons)

    # 8. Strategy outputting NaN/Inf weights -> MUST fail Gate 1
    def nan_weight_builder(ctx: StrategyContext) -> pd.DataFrame:
        out = _causal_momentum_builder(ctx)
        out.iloc[0, out.columns.get_loc("weight")] = np.nan
        return out

    pp8 = evaluate_strategy(
        card=_make_card("ce8_nan_weights"),
        market_data=md,
        mode="entrypoint",
        builder=nan_weight_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce8",
        ledger_path=tmp_path / "ledger8.jsonl",
    )
    assert pp8.verdict == "REJECT"

    # 9. Input row-order sensitive strategy (missing sort_values before shift) -> MUST fail Gate 1
    def order_sensitive_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()  # Intentionally NOT sorted by (symbol, date)
        df["mom"] = df.groupby("symbol", sort=False)["close"].pct_change(3)
        rows = []
        for d, grp in df.dropna(subset=["mom"]).groupby("date", sort=True):
            for s in grp.sort_values("mom", ascending=False).head(4)["symbol"]:
                rows.append({"date": d, "symbol": s, "weight": 0.08})
        return pd.DataFrame(rows)

    pp9 = evaluate_strategy(
        card=_make_card("ce9_order_sensitive"),
        market_data=md,
        mode="entrypoint",
        builder=order_sensitive_builder,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "ce9",
        ledger_path=tmp_path / "ledger9.jsonl",
    )
    assert pp9.verdict == "REJECT"
    assert any("ROW_ORDER_DEPENDENT" in r for r in pp9.reasons)

    # 10. Strictly causal, stable, orthogonal benchmark strategy -> FULL PASS + verify + FPE export
    # Build a clean panel with persistent causal winners (first 6 symbols steadily outperform)
    rng_g = np.random.default_rng(999)
    n_g = 260
    g_dates = pd.date_range("2023-01-03", periods=n_g, freq="B")
    g_rows = []
    for i in range(12):
        sym = f"{601000 + i:06d}.SH"
        ind = f"IND_{i % 6}"
        drift = 0.0020 if i < 6 else -0.0005
        r_arr = rng_g.normal(drift, 0.006, size=n_g)
        c_arr = 15.0 * np.cumprod(1.0 + r_arr)
        for t, d in enumerate(g_dates):
            g_rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": float(c_arr[t]),
                    "high": float(c_arr[t] * 1.005),
                    "low": float(c_arr[t] * 0.995),
                    "close": float(c_arr[t]),
                    "vwap": float(c_arr[t]),
                    "raw_close": float(c_arr[t]),
                    "volume": 5_000_000.0,
                    "adv20": 120_000_000.0,
                    "industry": ind,
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                }
            )
    md_good = pd.DataFrame(g_rows)
    good_bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=pd.DataFrame(
            {"live_orth": rng_g.normal(0.0001, 0.01, size=n_g)},
            index=pd.DatetimeIndex(g_dates),
        ),
        pit_factors_5f=pd.DataFrame({"mkt": rng_g.normal(0.0, 0.01, size=n_g)}, index=pd.DatetimeIndex(g_dates)),
        production_feeds_catalog=frozenset({"stock_daily"}),
        bundle_meta={"bundle_version": "good_v1"},
        age_days=1,
        is_stale=False,
    )
    good_card = _make_card("ce10_causal_benchmark")

    def stable_causal_benchmark_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df["mom20"] = df.groupby("symbol", sort=False)["close"].pct_change(20)
        df = df.dropna(subset=["mom20"])
        all_d = sorted(df["date"].unique())
        # Rebalance every 20 trading days (low turnover, strictly causal)
        rebal_d = set(all_d[::20])
        rows = []
        for d, grp in df[df["date"].isin(rebal_d)].groupby("date", sort=True):
            picks = grp.sort_values(["mom20", "symbol"], ascending=[False, True]).head(6)
            for sym in picks["symbol"]:
                rows.append({"date": d, "symbol": sym, "weight": 0.10})
        return pd.DataFrame(rows)

    ce10_dir = tmp_path / "ce10"
    pp10 = evaluate_strategy(
        card=good_card,
        market_data=md_good,
        mode="entrypoint",
        builder=stable_causal_benchmark_builder,
        reference_bundle=good_bundle,
        ortho_scope="incremental",
        output_dir=ce10_dir,
        ledger_path=tmp_path / "ledger10.jsonl",
    )
    assert pp10.verdict == "PASS", f"Expected causal benchmark PASS, got reasons={pp10.reasons}"
    pp10_path = ce10_dir / "ce10_causal_benchmark_passport.json"
    expected_sha = compute_logic_sha256(stable_causal_benchmark_builder, good_card)
    ver10 = verify_strategy_passport(pp10_path, verify_weights=True, expected_logic_sha256=expected_sha)
    assert ver10.valid, f"Official verifier rejected valid PASS passport: {ver10.errors}"

    fpe_out = export_passports_for_fpe(
        passports_dir=ce10_dir,
        output_dir=tmp_path / "fpe_export",
        verify_weights=True,
        fail_on_invalid=True,
    )
    assert fpe_out.exported_strategies == ("ce10_causal_benchmark",)
    assert (fpe_out.run_bundle_dir / "standalone_strategy_daily_pnl.parquet").exists()
    assert (fpe_out.run_bundle_dir / "runtime_specs.json").exists()
