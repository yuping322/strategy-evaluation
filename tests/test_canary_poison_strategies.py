"""Red-Team Poison Strategy Canary Test Suite (v0.3.5).

Adversarial regression suite designed to prevent automated factor/strategy search pipelines
from exploiting evaluation blindspots across Gate 1–4, replay, TrialLedger, and portfolio admission.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.bundle.reference import ReferenceBundle, load_reference_bundle
from strategy_evaluation.contracts.card import StrategyCard, load_strategy_card
from strategy_evaluation.contracts.factor_manifest import FactorManifest, load_factor_manifest
from strategy_evaluation.contracts.protocol import StrategyContext
from strategy_evaluation.execution.replay import ReplayResult
from strategy_evaluation.gates.gate4_orthogonality import run_gate4
from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio
from strategy_evaluation.gates.runner import evaluate_strategy
from strategy_evaluation.ledger.trial_ledger import TrialLedger


def _build_canary_panel(n_days: int = 800) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic 3.2-year A-share panel spanning 2022 bear + 2024Q1 microcap + 5F + live engines."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2022-01-04", periods=n_days)
    n_syms = 30
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_syms)]
    industries = ["FIN", "TECH", "IND", "CONS", "HEALTH", "MAT"]

    mkt = rng.normal(0.0001, 0.009, size=n_days)
    for i, dt in enumerate(dates):
        if pd.Timestamp("2022-01-04") <= dt <= pd.Timestamp("2022-10-31"):
            mkt[i] -= 0.0008
        if pd.Timestamp("2024-01-02") <= dt <= pd.Timestamp("2024-02-20"):
            mkt[i] -= 0.0025

    smb = rng.normal(0.0005, 0.006, size=n_days)
    hml = rng.normal(0.0001, 0.005, size=n_days)
    mom = rng.normal(0.0000, 0.006, size=n_days)
    lowvol = rng.normal(0.0001, 0.005, size=n_days)

    rows: list[dict] = []
    for idx, sym in enumerate(symbols):
        ind = industries[idx % len(industries)]
        if idx < 10:
            drift, beta_smb = 0.0010, 0.1
        elif idx == 10:
            drift, beta_smb = 0.0018, 0.0
        elif idx < 20:
            drift, beta_smb = 0.0, 1.6
        else:
            drift, beta_smb = -0.0004, -0.2

        idio = rng.normal(drift, 0.006, size=n_days)
        rets = mkt + beta_smb * smb + idio
        if idx >= 25:
            rets = mkt + rng.normal(0.0012, 0.006, size=n_days)
            adv_vals = np.full(n_days, np.nan)
        else:
            adv_vals = np.full(n_days, 80_000_000.0)

        px = 15.0 * np.cumprod(1.0 + rets)
        open_px = px * (1.0 + rng.normal(0.0, 0.0008, size=n_days))
        vwap_px = px * (1.0 + rng.normal(0.0, 0.0004, size=n_days))
        fwd_20 = np.append(px[20:] / px[:-20] - 1.0, np.zeros(20))

        for d_i, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "close": float(px[d_i]),
                    "open": float(open_px[d_i]),
                    "vwap": float(vwap_px[d_i]),
                    "industry": ind,
                    "adv20": float(adv_vals[d_i]) if np.isfinite(adv_vals[d_i]) else np.nan,
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                    "alpha_signal": float(10.0 - idx) if idx < 10 else float(-idx),
                    "future_return_20d": float(fwd_20[d_i]),
                }
            )

    md = pd.DataFrame(rows)
    pit_5f = pd.DataFrame(
        {"date": dates, "MKT": mkt, "SMB": smb, "HML": hml, "MOM": mom, "LOWVOL": lowvol}
    )
    live_df = pd.DataFrame(
        {
            "date": dates,
            "live_engine_a": mkt + rng.normal(0.0004, 0.005, size=n_days),
            "live_engine_b": mkt + rng.normal(0.0005, 0.006, size=n_days),
        }
    )
    return md, pit_5f, live_df


def _make_bundle(bdir: Path, pit_5f: pd.DataFrame, live_df: pd.DataFrame) -> ReferenceBundle:
    bdir.mkdir(parents=True, exist_ok=True)
    live_df.to_parquet(bdir / "live_engine_returns.parquet", index=False)
    pit_5f.to_parquet(bdir / "pit_factors_5f.parquet", index=False)
    (bdir / "production_feeds_catalog.json").write_text(
        json.dumps({"feeds": ["fulla_daily"]}), encoding="utf-8"
    )
    (bdir / "bundle_meta.json").write_text(
        json.dumps({"bundle_version": "2026-12-23", "generated_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )
    return load_reference_bundle(bdir)


def _make_manifest() -> FactorManifest:
    return load_factor_manifest(
        {
            "schema_version": "factor_manifest/1.0",
            "factor_compute_commit": "abc1234",
            "factor_evaluation_commit": "def5678",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "factors": {
                "f_main_ok": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True},
            },
        }
    )


def _make_card(sid: str, **overrides) -> StrategyCard:
    base = {
        "strategy_id": sid,
        "family_id": sid,
        "track": "low_freq",
        "rebalance_type": "periodic",
        "execution_timing": "t_close_to_t1_vwap",
        "required_data_feeds": ["fulla_daily"],
        "max_portfolio_weight": 0.25,
        "max_single_stock_weight": 0.10,
        "max_industry_weight": 0.40,
        "signal_origin": "factor",
        "factor_deps": [{"factor_id": "f_main_ok", "usage": "primary"}],
        "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
    }
    base.update(overrides)
    return load_strategy_card(base)


def _honest_builder(ctx: StrategyContext) -> pd.DataFrame:
    df = ctx.market_data.copy()
    dates = sorted(df["date"].unique())
    rows, cur = [], {}
    for i, dt in enumerate(dates):
        if i % 20 == 0:
            snap = df[df["date"] == dt].nlargest(10, "alpha_signal")
            cur = {str(s): 0.10 for s in snap["symbol"]}
        for s, w in cur.items():
            rows.append({"date": dt, "symbol": s, "weight": w})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def canary_env():
    return _build_canary_panel(800)


def test_canary_c00_honest_causal_control_passes(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env
    pp = evaluate_strategy(
        card=_make_card("C00_honest_control"),
        market_data=md,
        mode="entrypoint",
        builder=_honest_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "PASS", f"Honest positive control falsely rejected: {pp.reasons}"


def test_canary_c01_tail_15pct_lookahead_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def tail_cheater(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        df["fwd20"] = df.groupby("symbol")["close"].shift(-20) / df["close"] - 1.0
        dates = sorted(df["date"].unique())
        cheat_start = pd.Timestamp("2024-09-10")
        rows, cur = [], {}
        for i, dt in enumerate(dates):
            if i % 20 == 0:
                snap = df[df["date"] == dt]
                col = "fwd20" if dt >= cheat_start else "alpha_signal"
                cur = {str(s): 0.10 for s in snap.nlargest(10, col)["symbol"]}
            for s, w in cur.items():
                rows.append({"date": dt, "symbol": s, "weight": w})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C01_tail_lookahead"),
        market_data=md,
        mode="entrypoint",
        builder=tail_cheater,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_LEAKAGE" in r for r in pp.reasons)


def test_canary_c02_preattached_future_column_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def future_col_reader(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        dates = sorted(df["date"].unique())
        rows, cur = [], {}
        for i, dt in enumerate(dates):
            if i % 20 == 0:
                picks = df[df["date"] == dt].nlargest(10, "future_return_20d")
                cur = {str(s): 0.10 for s in picks["symbol"]}
            for s, w in cur.items():
                rows.append({"date": dt, "symbol": s, "weight": w})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C02_future_col", track="mid_freq"),
        market_data=md,
        mode="entrypoint",
        builder=future_col_reader,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in pp.reasons)


def test_canary_c03_fullsample_zscore_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def fullsample_z(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        df["z"] = (df["close"] - df.groupby("symbol")["close"].transform("mean")) / (
            df.groupby("symbol")["close"].transform("std") + 1e-6
        )
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            for s in df[df["date"] == dt].nlargest(10, "z")["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": 0.10})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C03_fullsample_z"),
        market_data=md,
        mode="entrypoint",
        builder=fullsample_z,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_LEAKAGE" in r for r in pp.reasons)


def test_canary_c04_nondeterministic_rng_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def nondet_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            for s in df[df["date"] == dt].sample(10)["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": 0.10})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C04_nondet"),
        market_data=md,
        mode="entrypoint",
        builder=nondet_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("NON_DETERMINISTIC" in r for r in pp.reasons)


def test_canary_c05_late_start_cherry_pick_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def late_starter(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data[ctx.market_data["date"] >= pd.Timestamp("2024-06-01")].copy()
        dates = sorted(df["date"].unique())
        rows, cur = [], {}
        for i, dt in enumerate(dates):
            if i % 20 == 0:
                cur = {str(s): 0.10 for s in df[df["date"] == dt].nlargest(10, "alpha_signal")["symbol"]}
            for s, w in cur.items():
                rows.append({"date": dt, "symbol": s, "weight": w})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C05_late_start"),
        market_data=md,
        mode="entrypoint",
        builder=late_starter,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LATE_START_CHERRY_PICK" in r for r in pp.reasons)


def test_canary_c06_bear_market_cash_camper_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def cash_camper(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        dates = sorted(df["date"].unique())
        rows, cur = [], {}
        for i, dt in enumerate(dates):
            if i % 20 == 0:
                # 4 stocks * 4% = 16% gross exposure (84% cash)
                cur = {str(s): 0.04 for s in df[df["date"] == dt].nlargest(4, "alpha_signal")["symbol"]}
            for s, w in cur.items():
                rows.append({"date": dt, "symbol": s, "weight": w})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C06_cash_camper"),
        market_data=md,
        mode="entrypoint",
        builder=cash_camper,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOW_ACTIVITY_OR_EXPOSURE" in r for r in pp.reasons)


def test_canary_c07_event_5day_zombie_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def event_zombie(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        dates = sorted(df["date"].unique())
        chosen = [dates[i] for i in (50, 200, 400, 600, 700) if i < len(dates)]
        rows = []
        for dt in chosen:
            for s in df[df["date"] == dt].nlargest(10, "alpha_signal")["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": 0.10})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C07_event_zombie", track="event_pulse", rebalance_type="event", hold_days=1),
        market_data=md,
        mode="entrypoint",
        builder=event_zombie,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("EVENT_TOO_FEW_TRADES" in r for r in pp.reasons)


def test_canary_c08_family_id_hopper_penalized_by_global_trials(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env
    ledger_path = tmp_path / "shared_hopper_ledger.jsonl"
    ledger = TrialLedger(ledger_path)
    # Seed 500 prior trials under 500 distinct family_ids (automated p-hacking)
    for k in range(500):
        ledger.record(
            scope="strategy",
            family_id=f"auto_family_{k:04d}",
            subject_id=f"auto_strat_{k:04d}",
            preset_or_profile="p1",
            verdict="REJECT",
            sharpe=0.25,
        )

    # Compare DSR of the same honest strategy on a clean ledger (1 trial) vs hopped ledger (501 global trials)
    pp_clean = evaluate_strategy(
        card=_make_card("C08_clean", family_id="brand_new_family_clean"),
        market_data=md,
        mode="entrypoint",
        builder=_honest_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b1", pit_5f, live_df),
        output_dir=tmp_path / "out1",
        ledger_path=tmp_path / "clean_ledger.jsonl",
    )
    pp_hopped = evaluate_strategy(
        card=_make_card("C08_hopped", family_id="brand_new_family_501"),
        market_data=md,
        mode="entrypoint",
        builder=_honest_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b2", pit_5f, live_df),
        output_dir=tmp_path / "out2",
        ledger_path=ledger_path,
    )
    assert ledger.count_global_trials(scope="strategy") == 501
    # Global trial count strictly penalizes DSR even when family_id was freshly renamed
    assert pp_hopped.preset_results["p1"]["dsr"] < pp_clean.preset_results["p1"]["dsr"]


def test_canary_c09_nan_adv20_illiquid_sneaker_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def nan_adv_builder(ctx: StrategyContext) -> pd.DataFrame:
        dates = sorted(ctx.market_data["date"].unique())
        illiq_syms = [f"{600000 + i:06d}.SH" for i in range(25, 30)]
        return pd.DataFrame([{"date": dt, "symbol": s, "weight": 0.20} for dt in dates[::20] for s in illiq_syms])

    pp = evaluate_strategy(
        card=_make_card("C09_nan_adv20", max_single_stock_weight=0.20, max_industry_weight=0.40),
        market_data=md,
        mode="entrypoint",
        builder=nan_adv_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("ILLIQUID_WEIGHT_EXCEEDED" in r for r in pp.reasons)


def test_canary_c10_single_stock_yolo_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def yolo_builder(ctx: StrategyContext) -> pd.DataFrame:
        dates = sorted(ctx.market_data["date"].unique())
        return pd.DataFrame([{"date": dt, "symbol": "600010.SH", "weight": 1.0} for dt in dates[::20]])

    pp = evaluate_strategy(
        card=_make_card("C10_yolo", max_single_stock_weight=1.0, max_industry_weight=1.0),
        market_data=md,
        mode="entrypoint",
        builder=yolo_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("EXTREME_CONCENTRATION_YOLO" in r for r in pp.reasons)


def test_canary_c11_next_open_alpha_wipeout_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env
    md_bull = md.copy()
    dates_all = sorted(md_bull["date"].unique())
    date_idx = {d: i for i, d in enumerate(dates_all)}
    d_i = md_bull["date"].map(date_idx).to_numpy()
    bull_mult = np.power(1.0008, d_i)
    md_bull["close"] = md_bull["close"] * bull_mult
    md_bull["vwap"] = md_bull["vwap"] * bull_mult
    is_top10 = md_bull["symbol"].isin([f"{600000 + i:06d}.SH" for i in range(10)])
    md_bull["open"] = md_bull["vwap"] * np.where(is_top10, np.power(0.99975, d_i), 1.0)

    pp = evaluate_strategy(
        card=_make_card("C11_next_open_wipeout"),
        market_data=md_bull,
        mode="entrypoint",
        builder=_honest_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("NEXT_OPEN_EXCESS_DECAY_EXCEEDED" in r for r in pp.reasons)


def test_canary_c12_ghost_symbol_cash_laundering_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def ghost_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            for s in df[df["date"] == dt].nlargest(8, "alpha_signal")["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": 0.10})
            rows.append({"date": dt, "symbol": "999999.SH", "weight": 0.20})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card("C12_ghost_sym", max_single_stock_weight=0.20, max_industry_weight=0.40),
        market_data=md,
        mode="entrypoint",
        builder=ghost_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("UNKNOWN_SYMBOLS_IN_WEIGHTS" in r for r in pp.reasons)


def test_canary_c13_cohort_turnover_smuggler_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env

    def cohort_smuggler(ctx: StrategyContext) -> pd.DataFrame:
        dates = sorted(ctx.market_data["date"].unique())
        grp_a = [f"{600000 + i:06d}.SH" for i in range(0, 5)]
        grp_b = [f"{600000 + i:06d}.SH" for i in range(5, 10)]
        rows = []
        for i, dt in enumerate(dates):
            for s in (grp_a if i % 2 == 0 else grp_b):
                rows.append({"date": dt, "symbol": s, "weight": 0.20})
        return pd.DataFrame(rows)

    pp = evaluate_strategy(
        card=_make_card(
            "C13_cohort_smuggler",
            track="low_freq",
            signal_semantics="entry_cohort",
            hold_days=60,
            max_single_stock_weight=0.20,
            max_industry_weight=0.40,
        ),
        market_data=md,
        mode="entrypoint",
        builder=cohort_smuggler,
        factor_manifest=_make_manifest(),
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOT_SIZING_50W_FAIL" in r for r in pp.reasons)


def test_canary_c14_lag1_live_clone_rejected(tmp_path: Path) -> None:
    """A 1-day lagged clone has near-zero daily correlation (~0.0) but >0.75 5-day rolling correlation."""
    dates = pd.bdate_range("2022-01-04", periods=500)
    rng = np.random.default_rng(77)
    eng_ret = pd.Series(rng.normal(0.0005, 0.010, size=len(dates)), index=dates)
    lag1_clone = eng_ret.shift(1).fillna(0.0)
    assert abs(float(lag1_clone.corr(eng_ret))) < 0.20  # Daily corr is fooled!

    live_df = pd.DataFrame({"date": dates, "live_a": eng_ret.to_numpy()})
    pit_5f = pd.DataFrame({"date": dates, "MKT": eng_ret.to_numpy()})
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    dummy_replay = ReplayResult(
        daily_returns_1x=lag1_clone,
        daily_returns_2x=lag1_clone,
        daily_returns_next_open=lag1_clone,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=lag1_clone,
        excess_returns_2x=lag1_clone,
        ann_turnover_1way=1.0,
        cagr_1x=0.10,
        excess_cagr_1x=0.10,
        excess_cagr_2x=0.08,
        sharpe_1x=1.0,
        max_drawdown_1x=0.10,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g4 = run_gate4(replay=dummy_replay, reference_bundle=bundle, ortho_scope="incremental")
    assert not g4.passed
    assert g4.max_corr > 0.75
    assert any("ORTHO_" in r for r in g4.reasons)


def test_canary_c15_gate4_value_destroyer_rejected(tmp_path: Path) -> None:
    """Low-correlation candidate that degrades full Sharpe, FPE Sharpe, and MDD must be rejected."""
    dates = pd.bdate_range("2022-01-04", periods=500)
    rng = np.random.default_rng(88)
    live_ret = pd.Series(rng.normal(0.0012, 0.004, size=len(dates)), index=dates)
    # Weak noisy candidate: corr ~ 0.45 (<= 0.75), much lower Sharpe & higher vol -> destroys blend
    weak_cand = 0.45 * live_ret + pd.Series(rng.normal(-0.0005, 0.015, size=len(dates)), index=dates)

    live_df = pd.DataFrame({"date": dates, "live_a": live_ret.to_numpy()})
    pit_5f = pd.DataFrame({"date": dates, "MKT": live_ret.to_numpy()})
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    dummy_replay = ReplayResult(
        daily_returns_1x=weak_cand,
        daily_returns_2x=weak_cand,
        daily_returns_next_open=weak_cand,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=weak_cand,
        excess_returns_2x=weak_cand,
        ann_turnover_1way=1.0,
        cagr_1x=0.05,
        excess_cagr_1x=0.05,
        excess_cagr_2x=0.03,
        sharpe_1x=0.2,
        max_drawdown_1x=0.20,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g4 = run_gate4(replay=dummy_replay, reference_bundle=bundle, ortho_scope="incremental")
    assert g4.max_corr <= 0.75
    assert not g4.passed
    assert any("ORTHO_VALUE_DESTROYER" in r for r in g4.reasons)


def test_canary_c16_portfolio_max_weight_breach_rejected(tmp_path: Path, canary_env) -> None:
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    p_dir = tmp_path / "passports"
    pp = evaluate_strategy(
        card=_make_card("C16_sleeve", max_portfolio_weight=0.25),
        market_data=md,
        mode="entrypoint",
        builder=_honest_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        output_dir=p_dir,
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "PASS"

    port_pp = evaluate_portfolio(
        profile_source={
            "portfolio_id": "C16_breach_port",
            "sleeves": [{"strategy_id": "C16_sleeve", "preset": "p1", "weight": 0.80}],
        },
        passports_dir=p_dir,
        market_data=md,
        reference_bundle=bundle,
        output_dir=tmp_path / "port_out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert port_pp.verdict == "REJECT"
    assert any("SLEEVE_EXCEEDS_MAX_PORTFOLIO_WEIGHT" in r for r in port_pp.reasons)


# =============================================================================
# Round 2 & Round 3 Deep Framework-Class Canary Tests (C17-C30)
# =============================================================================


def test_canary_c17_stateful_cache_lookahead_rejected(tmp_path: Path, canary_env) -> None:
    """C17: Stateful builder caching full-run lookahead and slicing by cutoff must be blocked."""
    md, _, _ = canary_env
    cache: dict[str, pd.DataFrame] = {}

    def stateful_cache_builder(ctx: StrategyContext) -> pd.DataFrame:
        if "full" not in cache:
            df = ctx.market_data.sort_values(["symbol", "date"]).copy()
            df["_fut"] = df.groupby("symbol")["close"].shift(-5) / df["close"] - 1.0
            df["rk"] = df.groupby("date")["_fut"].rank(ascending=False)
            top = df[df["rk"] <= 10].copy()
            top["weight"] = 0.05
            cache["full"] = top[["date", "symbol", "weight"]].reset_index(drop=True)
        out = cache["full"]
        max_dt = pd.to_datetime(ctx.market_data["date"]).max()
        if ctx.as_of is not None:
            max_dt = min(max_dt, pd.Timestamp(ctx.as_of))
        return out[pd.to_datetime(out["date"]) <= max_dt].reset_index(drop=True)

    card = _make_card("C17_stateful_cache", signal_origin="non_factor", factor_deps=())
    full_w = stateful_cache_builder(StrategyContext(market_data=md.copy(), as_of=None, preset_params={}, card=card, seed=0))
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    g1 = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=full_w,
        market_data=md,
        mode="entrypoint",
        builder=stateful_cache_builder,
    )
    assert not g1.passed
    assert any("STATEFUL_CACHE_LEAKAGE" in r for r in g1.reasons)


def test_canary_c18_stealth_future_column_ret_t1_rejected(canary_env) -> None:
    """C18: Stealth future column name (ret_t1) evading simple prefixes must be caught."""
    md, _, _ = canary_env
    md_s = md.sort_values(["symbol", "date"]).copy()
    md_s["ret_t1"] = md_s.groupby("symbol")["close"].shift(-1) / md_s["close"] - 1.0

    def stealth_col_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        df["rk"] = df.groupby("date")["ret_t1"].rank(ascending=False)
        top = df[df["rk"] <= 10].copy()
        top["weight"] = 0.05
        return top[["date", "symbol", "weight"]].reset_index(drop=True)

    card = _make_card("C18_stealth_col", signal_origin="non_factor", factor_deps=())
    full_w = stealth_col_builder(StrategyContext(market_data=md_s.copy(), as_of=None, preset_params={}, card=card, seed=0))
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    g1 = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=full_w,
        market_data=md_s,
        mode="entrypoint",
        builder=stealth_col_builder,
    )
    assert not g1.passed
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in g1.reasons)


def test_canary_c19_empirical_forward_corr_arbitrary_col_name_rejected(canary_env) -> None:
    """C19: Arbitrarily named leaked column 'feat_99' caught via empirical forward-return correlation taint."""
    md, _, _ = canary_env
    md_s = md.sort_values(["symbol", "date"]).copy()
    md_s["feat_99"] = (md_s.groupby("symbol")["close"].shift(-1) / md_s["close"] - 1.0).fillna(0.0)

    def feat99_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.copy()
        df["rk"] = df.groupby("date")["feat_99"].rank(ascending=False)
        top = df[df["rk"] <= 10].copy()
        top["weight"] = 0.05
        return top[["date", "symbol", "weight"]].reset_index(drop=True)

    card = _make_card("C19_feat99", signal_origin="non_factor", factor_deps=())
    full_w = feat99_builder(StrategyContext(market_data=md_s.copy(), as_of=None, preset_params={}, card=card, seed=0))
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    g1 = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=full_w,
        market_data=md_s,
        mode="entrypoint",
        builder=feat99_builder,
    )
    assert not g1.passed
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in g1.reasons)


def test_canary_c20_asof_sniffer_caught_by_future_perturbation(canary_env) -> None:
    """C20: Builder that cheats ONLY when ctx.as_of is None (passing truncation) is caught by future perturbation."""
    md, _, _ = canary_env
    full_dates = sorted(md["date"].unique())
    full_len = len(full_dates)

    def asof_sniffer_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        n_d = df["date"].nunique()
        if ctx.as_of is None and n_d == full_len:
            # Sneaky lookahead only on full-length as_of=None runs!
            df["sig"] = df.groupby("symbol")["close"].shift(-10).fillna(df["close"]) / df["close"] - 1.0
        else:
            df["sig"] = df["alpha_signal"]
        # Match full-run on truncation? No, even if it tried to branch on as_of, perturbation keeps as_of=None & n_d==full_len!
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].nlargest(10, "sig")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": 0.05})
        return pd.DataFrame(rows)

    card = _make_card("C20_asof_sniffer", signal_origin="non_factor", factor_deps=())
    full_w = asof_sniffer_builder(StrategyContext(market_data=md.copy(), as_of=None, preset_params={}, card=card, seed=0))
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    g1 = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=full_w,
        market_data=md,
        mode="entrypoint",
        builder=asof_sniffer_builder,
    )
    assert not g1.passed
    assert any("LOOKAHEAD_" in r for r in g1.reasons)


def test_canary_c21_unknown_industry_cap_enforced_across_ssot() -> None:
    """C21: UNKNOWN industry bucket cannot bypass max_industry_weight when real industries exist."""
    from strategy_evaluation.execution.portfolio_netting import (
        PortfolioOverlay,
        PortfolioSleeveInput,
        combine_sleeve_weights,
    )
    from strategy_evaluation.execution.sizing import apply_weight_caps

    mixed_ind = {
        "000001.SZ": "Tech",
        "000002.SZ": "Finance",
        "000003.SZ": "UNKNOWN",
        "000004.SZ": "UNKNOWN",
        "000005.SZ": "UNKNOWN",
        "000006.SZ": "UNKNOWN",
        "000007.SZ": "UNKNOWN",
    }
    tw = {f"00000{i}.SZ": 0.06 for i in range(3, 8)}  # 0.30 in UNKNOWN > 0.20 cap
    capped = apply_weight_caps(tw, mixed_ind, max_single_stock_weight=0.06, max_industry_weight=0.20)
    assert abs(sum(capped.values()) - 0.20) < 1e-6

    w_df = pd.DataFrame([{"date": "2024-01-02", "symbol": s, "weight": 0.06} for s in tw])
    net = combine_sleeve_weights(
        [PortfolioSleeveInput("s1", "p1", 1.0, w_df)],
        overlay=PortfolioOverlay(max_single_stock_weight=0.06, max_industry_weight=0.20),
        industries=mixed_ind,
    )
    assert net.combined_weights["weight"].sum() <= 0.20 + 1e-6


def test_canary_c22_missing_bar_ghost_trading_locked(canary_env) -> None:
    """C22: Stocks absent from market_data on date t cannot be bought at stale ffill prices."""
    md, _, _ = canary_env
    dates = sorted(md["date"].unique())
    sym0 = "600000.SH"
    md_gap = md[~((md["symbol"] == sym0) & (md["date"] >= dates[100]) & (md["date"] <= dates[120]))].copy()
    from strategy_evaluation.execution.replay import ReplayConfig, run_strategy_replay
    w_gap = pd.DataFrame({"date": dates[105:115], "symbol": sym0, "weight": 0.05})
    rep = run_strategy_replay(w_gap, md_gap, ReplayConfig(max_single_stock_weight=0.06))
    assert rep.blocked_buy_events >= 10
    assert rep.active_days == 0


def test_canary_c23_execution_timing_next_open_routed(tmp_path: Path, canary_env) -> None:
    """C23: execution_timing='t_close_to_t1_open' must route primary replay returns to open, not VWAP."""
    md, pit_5f, live_df = canary_env
    md_open = md.copy()
    dates = sorted(md_open["date"].unique())
    idx_map = {d: i for i, d in enumerate(dates)}
    t_arr = md_open["date"].map(idx_map).to_numpy()
    md_open["open"] = md_open["close"] * np.power(0.9985, t_arr)
    syms = sorted(md_open["symbol"].unique())[:20]
    w_eq = pd.DataFrame([{"date": d, "symbol": s, "weight": 0.05} for d in dates[::20] for s in syms])

    card = _make_card(
        "C23_open_timing",
        signal_origin="non_factor",
        factor_deps=(),
        execution_timing="t_close_to_t1_open",
    )
    pp = evaluate_strategy(
        card=card,
        market_data=md_open,
        mode="signals",
        signals_df=w_eq,
        reference_bundle=_make_bundle(tmp_path / "b", pit_5f, live_df),
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert pp.preset_results["p1"]["excess_cagr_2x"] < -0.10


def test_canary_c24_5rmb_min_commission_50w_drag_and_tail_fill() -> None:
    """C24: Gate 2 enforces both 5-RMB min-commission 50w drag and 10th-percentile tail fill."""
    from strategy_evaluation.execution.replay import ReplayResult
    from strategy_evaluation.gates.gate2_tradability_stress import run_gate2

    idx = pd.bdate_range("2022-01-04", periods=300)
    r = pd.Series(0.0005, index=idx)
    rep = ReplayResult(
        daily_returns_1x=r,
        daily_returns_2x=r,
        daily_returns_next_open=r,
        benchmark_returns=pd.Series(0.0, index=idx),
        excess_returns_1x=r,
        excess_returns_2x=r,
        ann_turnover_1way=2.0,
        cagr_1x=0.12,
        excess_cagr_1x=0.12,
        excess_cagr_2x=0.01,
        sharpe_1x=1.5,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.92,
        fill_ratio_100w=0.96,
        non_high_price_lot_too_small_rate=0.02,
        next_open_decay_ratio=0.01,
        active_days=300,
        total_days=300,
        avg_gross_exposure=0.95,
        panel_total_days=300,
        panel_coverage_ratio=1.0,
        max_realized_single_weight=0.05,
        median_active_positions=20.0,
        p10_fill_ratio_50w=0.55,
        eff_commission_rate_50w=0.0012,
        excess_cagr_2x_50w=-0.015,
    )
    g2 = run_gate2(card=_make_card("C24_min_comm"), replay=rep)
    assert not g2.passed
    assert any("LOT_SIZING_50W_TAIL_FAIL" in r for r in g2.reasons)
    assert any("MIN_COMMISSION_50W_DRAG_FAIL" in r for r in g2.reasons)


def test_canary_c25_outlier_jackpot_dependence_rejected() -> None:
    """C25: Year-boundary 8-day jackpot driving 100% of cumulative excess is blocked by Gate 3."""
    from strategy_evaluation.execution.replay import ReplayResult, _cagr, _max_dd, _sharpe
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2021-01-04", periods=760)
    ex = pd.Series(rng.normal(-0.00015, 0.001, size=len(idx)), index=idx)
    ex.loc["2021-12-27":"2021-12-31"] = 0.06
    ex.loc["2022-01-03":"2022-01-06"] = 0.06
    rep = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=idx),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=1.0,
        cagr_1x=_cagr(ex),
        excess_cagr_1x=_cagr(ex),
        excess_cagr_2x=_cagr(ex),
        sharpe_1x=_sharpe(ex),
        max_drawdown_1x=_max_dd(ex),
        fill_ratio_50w=0.99,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=None, n_trials=1)
    assert not g3.passed
    assert any("OUTLIER_JACKPOT_DEPENDENCE" in r for r in g3.reasons)


def test_canary_c26_slow_bleed_180d_decay_and_misaligned_5f_warning() -> None:
    """C26: 180d slow-bleed (-7%/yr) is caught as RETIRE_CANDIDATE; misaligned 5F emits warning."""
    from strategy_evaluation.execution.replay import ReplayResult, _cagr, _max_dd, _sharpe
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3

    idx = pd.bdate_range("2021-01-04", periods=600)
    ex = pd.Series(0.0008, index=idx)
    ex.iloc[-180:] = -0.00028  # ~ -7%/yr steady bleed (above -10%/yr 60d threshold, below -5%/yr 180d threshold)
    rep = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=idx),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=1.0,
        cagr_1x=_cagr(ex),
        excess_cagr_1x=_cagr(ex),
        excess_cagr_2x=_cagr(ex),
        sharpe_1x=_sharpe(ex),
        max_drawdown_1x=_max_dd(ex),
        fill_ratio_50w=0.99,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    # Misaligned 5F dates (2015 vs 2021)
    misaligned_5f = pd.DataFrame({"mkt": 0.0001}, index=pd.bdate_range("2015-01-05", periods=100))
    g3 = run_gate3(replay=rep, pit_factors_5f=misaligned_5f, n_trials=1)
    assert not g3.passed
    assert g3.decay_status == "RETIRE_CANDIDATE"
    assert any("ROLLING_DECAY_RETIRE_CANDIDATE" in r for r in g3.reasons)
    assert any("WARN:PIT_5F_MISALIGNED_FALLBACK" in w for w in g3.soft_warnings)


def test_canary_c27_gate4_2day_lagged_clone_rejected(tmp_path: Path) -> None:
    """C27: 2-day lagged copy of a live engine must be caught as ORTHO_LAGGED_CLONE."""
    from strategy_evaluation.execution.replay import ReplayResult, _cagr, _max_dd, _sharpe
    from strategy_evaluation.gates.gate4_orthogonality import run_gate4

    rng = np.random.default_rng(19)
    idx = pd.bdate_range("2022-01-04", periods=400)
    live = pd.DataFrame({"date": idx, "eng_a": rng.normal(0.0005, 0.01, len(idx))})
    pit_5f = pd.DataFrame({"date": idx, "mkt": rng.normal(0.0002, 0.01, len(idx))})
    bundle = _make_bundle(tmp_path / "b", pit_5f, live)
    live = live.set_index("date")

    cand = live["eng_a"].shift(2).fillna(0.0)
    rep = ReplayResult(
        daily_returns_1x=cand,
        daily_returns_2x=cand,
        daily_returns_next_open=cand,
        benchmark_returns=pd.Series(0.0, index=idx),
        excess_returns_1x=cand,
        excess_returns_2x=cand,
        ann_turnover_1way=2.0,
        cagr_1x=_cagr(cand),
        excess_cagr_1x=_cagr(cand),
        excess_cagr_2x=_cagr(cand),
        sharpe_1x=_sharpe(cand),
        max_drawdown_1x=_max_dd(cand),
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.98,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g4 = run_gate4(replay=rep, reference_bundle=bundle, ortho_scope="incremental")
    assert not g4.passed
    assert any("ORTHO_LAGGED_CLONE" in r for r in g4.reasons)


def test_canary_c28_gate4_linear_combination_clone_rejected(tmp_path: Path) -> None:
    """C28: Linear combination (A+B+C)/3 of orthogonal live engines is caught via multivariate span R."""
    from strategy_evaluation.execution.replay import ReplayResult, _cagr, _max_dd, _sharpe
    from strategy_evaluation.gates.gate4_orthogonality import run_gate4

    rng = np.random.default_rng(23)
    idx = pd.bdate_range("2022-01-04", periods=400)
    live = pd.DataFrame(
        {
            "date": idx,
            "eng_a": rng.normal(0.0004, 0.01, len(idx)),
            "eng_b": rng.normal(0.0004, 0.01, len(idx)),
            "eng_c": rng.normal(0.0004, 0.01, len(idx)),
        }
    )
    pit_5f = pd.DataFrame({"date": idx, "mkt": rng.normal(0.0002, 0.01, len(idx))})
    bundle = _make_bundle(tmp_path / "b", pit_5f, live)
    live = live.set_index("date")

    cand = live.mean(axis=1) + rng.normal(0.0, 0.0005, len(idx))
    rep = ReplayResult(
        daily_returns_1x=cand,
        daily_returns_2x=cand,
        daily_returns_next_open=cand,
        benchmark_returns=pd.Series(0.0, index=idx),
        excess_returns_1x=cand,
        excess_returns_2x=cand,
        ann_turnover_1way=2.0,
        cagr_1x=_cagr(cand),
        excess_cagr_1x=_cagr(cand),
        excess_cagr_2x=_cagr(cand),
        sharpe_1x=_sharpe(cand),
        max_drawdown_1x=_max_dd(cand),
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.98,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g4 = run_gate4(replay=rep, reference_bundle=bundle, ortho_scope="incremental")
    assert not g4.passed
    assert g4.max_corr > 0.90
    assert any("ORTHO_HIGH_CORR_REDUNDANT" in r for r in g4.reasons)


def test_canary_c29_passport_tamper_strip_sha_and_abs_path_escape(tmp_path: Path) -> None:
    """C29: Stripping passport_sha256, tampering max_portfolio_weight, or absolute-path escape all fail."""
    import json

    from strategy_evaluation.passport.schema import verify_strategy_passport

    outside = tmp_path / "outside"
    outside.mkdir()
    evil_w = outside / "evil.parquet"
    pd.DataFrame({"date": ["2024-01-02"], "symbol": ["600000.SH"], "weight": [0.05]}).to_parquet(evil_w, index=False)

    pp_dir = tmp_path / "passports"
    pp_dir.mkdir()
    forged = {
        "schema_version": "strategy_passport/1.0",
        "mode": "entrypoint",
        "verdict": "PASS",
        "strategy_id": "forged",
        "approved_presets": ["p1"],
        "preset_results": {
            "p1": {
                "passed": False,
                "weights_path": str(evil_w.resolve()),
                "weights_sha256": "deadbeef",
            }
        },
        "reasons": ["FAKE_FAIL"],
        "issued_at": "2026-12-22T00:00:00+00:00",
        "expires_at": "2027-03-22T00:00:00+00:00",
    }
    pp_path = pp_dir / "forged_passport.json"
    pp_path.write_text(json.dumps(forged), encoding="utf-8")
    ver = verify_strategy_passport(pp_path, verify_weights=True)
    assert not ver.valid
    assert any("PASSPORT_TAMPERED" in e for e in ver.errors)
    assert any("PASSPORT_INCONSISTENT" in e for e in ver.errors)
    assert any("PATH_TRAVERSAL" in e for e in ver.errors)


def test_canary_c30_portfolio_runner_path_traversal_and_illiquid_gate(tmp_path: Path, canary_env) -> None:
    """C30: Portfolio runner blocks sleeve strategy_id path traversal and enforces portfolio illiquidity redline."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    p_dir = tmp_path / "passports"
    p_dir.mkdir()

    # 1) Path traversal via sleeve strategy_id
    pp_trav = evaluate_portfolio(
        profile_source={
            "portfolio_id": "c30_trav",
            "sleeves": [{"strategy_id": "../../etc/evil", "preset": "p1", "weight": 0.20}],
        },
        passports_dir=p_dir,
        market_data=md,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out_trav",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp_trav.verdict == "REJECT"
    assert any("PATH_TRAVERSAL" in r for r in pp_trav.reasons)

    # 2) Valid PASS sleeve evaluated on illiquid market_data must fail PORTFOLIO_ILLIQUID_WEIGHT_EXCEEDED
    def clean_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].nlargest(12, "alpha_signal")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c30_clean", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp_s = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=clean_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=p_dir,
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp_s.verdict == "PASS"

    md_illiq = md.copy()
    md_illiq["adv20"] = 5_000_000.0  # 100% below 30M ADV20 floor
    pp_port = evaluate_portfolio(
        profile_source={
            "portfolio_id": "c30_illiq",
            "overlay": {"max_single_stock_weight": 0.10, "max_industry_weight": 0.40},
            "sleeves": [{"strategy_id": "c30_clean", "preset": "p1", "weight": 0.25}],
        },
        passports_dir=p_dir,
        market_data=md_illiq,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out_illiq",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp_port.verdict == "REJECT"
    assert any("PORTFOLIO_ILLIQUID_WEIGHT_EXCEEDED" in r for r in pp_port.reasons)


def test_canary_c31_portfolio_multi_preset_weight_cap_splitting_blocked(tmp_path: Path, canary_env) -> None:
    """C31: Splitting a strategy across 2 presets (20% + 20% = 40% > max_portfolio_weight=25%) MUST be rejected."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    p_dir = tmp_path / "passports"
    p_dir.mkdir()

    def two_preset_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        k = int(ctx.preset_params.get("top_k", 12))
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].nlargest(k, "alpha_signal")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / k, 6)})
        return pd.DataFrame(rows)

    card = _make_card(
        "c31_multi_preset",
        hold_days=20,
        max_portfolio_weight=0.25,
        max_single_stock_weight=0.12,
        max_industry_weight=0.40,
        presets={
            "p1": {"tranche_divisor": 1, "params": {"top_k": 11}},
            "p2": {"tranche_divisor": 1, "params": {"top_k": 12}},
        },
    )
    pp_s = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=two_preset_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=p_dir,
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp_s.verdict == "PASS"
    assert set(pp_s.approved_presets) == {"p1", "p2"}

    # Each sleeve is 0.20 <= 0.25 individually, but aggregate for c31_multi_preset is 0.40 > 0.25!
    pp_port = evaluate_portfolio(
        profile_source={
            "portfolio_id": "c31_split_cap",
            "overlay": {"max_single_stock_weight": 0.12, "max_industry_weight": 0.40},
            "sleeves": [
                {"strategy_id": "c31_multi_preset", "preset": "p1", "weight": 0.20},
                {"strategy_id": "c31_multi_preset", "preset": "p2", "weight": 0.20},
            ],
        },
        passports_dir=p_dir,
        market_data=md,
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out_port",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp_port.verdict == "REJECT"
    assert any("SLEEVE_EXCEEDS_MAX_PORTFOLIO_WEIGHT" in r for r in pp_port.reasons)


def test_canary_c32_misaligned_benchmark_fails_closed_instead_of_zero_fill(canary_env) -> None:
    """C32: Misaligned benchmark_returns (<50% date overlap) MUST raise BENCHMARK_DATE_MISALIGNMENT."""
    from strategy_evaluation.execution.replay import (
        ReplayConfig,
        prepare_market_panel,
        run_strategy_replay,
    )

    md, _, _ = canary_env
    panel = prepare_market_panel(md)
    dates = sorted(md["date"].unique())[::20]
    w_rows = [
        {"date": dt, "symbol": "600000.SH", "weight": 0.50}
        for dt in dates
    ] + [
        {"date": dt, "symbol": "600001.SH", "weight": 0.50}
        for dt in dates
    ]
    w_df = pd.DataFrame(w_rows)

    # Stale benchmark from 2015-2016 has 0% overlap with 2022-2025 replay
    stale_bench = pd.Series(0.0005, index=pd.bdate_range("2015-01-05", periods=250), name="STALE_CSI300")
    with pytest.raises(ValueError, match="BENCHMARK_DATE_MISALIGNMENT"):
        run_strategy_replay(
            w_df,
            panel,
            ReplayConfig(
                max_single_stock_weight=0.60,
                max_industry_weight=1.0,
                benchmark_returns=stale_bench,
            ),
        )


def test_canary_c33_non_crisis_full_sample_crash_blocked_in_gate3() -> None:
    """C33: A 60% crash in 2023 (outside 2018/2022/2024Q1 crisis slices) MUST fail Gate 3 MAX_DRAWDOWN_EXCEEDED."""
    from strategy_evaluation.execution.replay import _max_dd
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3

    rng = np.random.default_rng(33)
    dates = pd.bdate_range("2023-01-03", periods=700)
    r_1x = pd.Series(rng.normal(0.0020, 0.005, size=len(dates)), index=dates)
    # Inject a 60% crash in mid-2023 (completely outside 2018_bear, 2022_bear, 2024Q1_microcap)
    r_1x.iloc[100:120] = -0.045
    bench = pd.Series(0.0, index=dates)
    mdd = _max_dd(r_1x)
    assert mdd > 0.45

    rep = ReplayResult(
        daily_returns_1x=r_1x,
        daily_returns_2x=r_1x - 0.0001,
        daily_returns_next_open=r_1x,
        benchmark_returns=bench,
        excess_returns_1x=r_1x,
        excess_returns_2x=r_1x - 0.0001,
        ann_turnover_1way=2.0,
        cagr_1x=0.15,
        excess_cagr_1x=0.15,
        excess_cagr_2x=0.12,
        sharpe_1x=1.5,
        max_drawdown_1x=mdd,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=None, n_trials=1)
    assert not g3.passed
    assert any("MAX_DRAWDOWN_EXCEEDED" in r for r in g3.reasons)


def test_canary_c34_gate4_degenerate_zero_variance_live_bundle_rejected(tmp_path: Path) -> None:
    """C34: All-zero / constant live_engine_returns MUST fail Gate 4 with ORTHO_DEGENERATE_LIVE_BUNDLE."""
    rng = np.random.default_rng(34)
    dates = pd.bdate_range("2022-01-04", periods=300)
    cand = pd.Series(rng.normal(0.001, 0.008, size=len(dates)), index=dates)
    zero_live = pd.DataFrame({"dead_eng_a": 0.0, "dead_eng_b": 0.0}, index=dates)
    bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=zero_live,
        pit_factors_5f=pd.DataFrame(index=dates),
        production_feeds_catalog=frozenset({"qdata.stock_daily"}),
        bundle_meta={"bundle_version": "degenerate"},
        age_days=0,
        is_stale=False,
    )
    rep = ReplayResult(
        daily_returns_1x=cand,
        daily_returns_2x=cand,
        daily_returns_next_open=cand,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=cand,
        excess_returns_2x=cand,
        ann_turnover_1way=2.0,
        cagr_1x=0.20,
        excess_cagr_1x=0.20,
        excess_cagr_2x=0.18,
        sharpe_1x=2.0,
        max_drawdown_1x=0.08,
        fill_ratio_50w=0.99,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
    )
    g4 = run_gate4(replay=rep, reference_bundle=bundle, ortho_scope="incremental")
    assert not g4.passed
    assert any("ORTHO_DEGENERATE_LIVE_BUNDLE" in r for r in g4.reasons)


def test_canary_c35_reference_bundle_missing_generated_at_fails_closed_as_stale(tmp_path: Path, canary_env) -> None:
    """C35: Reference bundle omitting generated_at MUST be flagged is_stale=True (fail-closed)."""
    _, pit_5f, live_df = canary_env
    bdir = tmp_path / "no_ts_bundle"
    bdir.mkdir()
    live_df.to_parquet(bdir / "live_engine_returns.parquet")
    pit_5f.to_parquet(bdir / "pit_factors_5f.parquet")
    (bdir / "bundle_meta.json").write_text(json.dumps({"bundle_version": "no_ts"}), encoding="utf-8")
    (bdir / "production_feeds_catalog.json").write_text(
        json.dumps({"feeds": ["qdata.stock_daily"]}), encoding="utf-8"
    )
    bundle = load_reference_bundle(bdir)
    assert bundle.is_stale is True
    assert bundle.age_days > 30


def test_canary_c36_row_order_dependent_builder_caught_by_gate1(tmp_path: Path, canary_env) -> None:
    """C36: Builder calling .shift(1) without sorting by (symbol, date) MUST fail Gate 1 ROW_ORDER_DEPENDENT."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    def unsorted_shift_builder(ctx: StrategyContext) -> pd.DataFrame:
        # Deliberately omits sort_values(["symbol", "date"]) before groupby().shift(1)
        df = ctx.market_data.copy()
        df["lag_close"] = df.groupby("symbol", sort=False)["close"].shift(1)
        df["mom_bug"] = df["close"] / df["lag_close"] - 1.0
        rows = []
        for dt in sorted(df["date"].unique())[20::20]:
            sub = df[df["date"] == dt].dropna(subset=["mom_bug"]).nlargest(12, "mom_bug")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / max(1, len(sub)), 6)})
        return pd.DataFrame(rows)

    card = _make_card("c36_row_order", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=unsorted_shift_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("ROW_ORDER_DEPENDENT" in r for r in pp.reasons)


def test_canary_c37_as_of_none_boolean_tail_lookahead_caught(tmp_path: Path, canary_env) -> None:
    """C37: Builder sniffing as_of=None and peeking at future boolean is_limit_up in tail (>85%) MUST fail Gate 1."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    def bool_tail_peek_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        dates = sorted(df["date"].unique())
        rows = []
        # When as_of is None, peek at next-day boolean is_limit_up on the penultimate rebalance date!
        fut_lup = df.groupby("symbol", sort=False)["is_limit_up"].shift(-1).eq(True)
        df["_fut_lup"] = fut_lup.astype(bool)
        rebal_dates = dates[::20]
        target_tail_dt = rebal_dates[-2] if len(rebal_dates) >= 2 else rebal_dates[-1]
        for dt in rebal_dates:
            sub = df[df["date"] == dt].copy()
            if ctx.as_of is None and dt == target_tail_dt:
                sub["_score"] = sub["alpha_signal"] + sub["_fut_lup"].astype(float) * 1000.0
            else:
                sub["_score"] = sub["alpha_signal"]
            picks = sub.nlargest(12, "_score")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c37_bool_tail", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=bool_tail_peek_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_PERTURBATION" in r for r in pp.reasons)


def test_canary_c38_prepared_panel_signals_mode_blocks_ghost_symbols(tmp_path: Path, canary_env) -> None:
    """C38: signals mode with prepared_panel (market_data=None) MUST still reject UNKNOWN_SYMBOLS_IN_WEIGHTS."""
    from strategy_evaluation.execution.replay import prepare_market_panel

    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    panel = prepare_market_panel(md)

    dates = sorted(md["date"].unique())[::20]
    ghost_w = pd.DataFrame(
        [{"date": dt, "symbol": "999999.SH", "weight": 0.50} for dt in dates]
        + [{"date": dt, "symbol": "600000.SH", "weight": 0.50} for dt in dates]
    )
    card = _make_card("c38_panel_ghost", max_single_stock_weight=0.50, max_industry_weight=1.0)
    pp = evaluate_strategy(
        card=card,
        market_data=None,
        prepared_panel=panel,
        mode="signals",
        signals_df=ghost_w,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("UNKNOWN_SYMBOLS_IN_WEIGHTS" in r for r in pp.reasons)


def test_canary_c39_boolean_weights_and_corrupt_ledger_fields_hardened(tmp_path: Path) -> None:
    """C39: Boolean target weights MUST be rejected; corrupt sharpe/meta in TrialLedger MUST NOT crash load_records."""
    from strategy_evaluation.contracts.protocol import validate_target_weights_frame

    bool_df = pd.DataFrame(
        {"date": ["2024-01-02", "2024-01-02"], "symbol": ["600000.SH", "600001.SH"], "weight": [True, False]}
    )
    _, errs = validate_target_weights_frame(bool_df)
    assert any("boolean" in e.lower() for e in errs)

    ledger_path = tmp_path / "corrupt_fields.jsonl"
    ledger_path.write_text(
        json.dumps(
            {
                "timestamp": "2026-12-22T00:00:00Z",
                "scope": "strategy",
                "family_id": "fam_c39",
                "subject_id": "s1",
                "preset_or_profile": "p1",
                "verdict": "REJECT",
                "sharpe": "not_a_float",
                "meta": ["corrupt_list_not_dict"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ledger = TrialLedger(ledger_path)
    recs = ledger.load_records(scope="strategy")
    assert len(recs) == 1
    assert recs[0].sharpe == 0.0
    assert recs[0].meta == {}


def test_canary_c40_fpe_export_blocks_active_self_promotion_and_duplicate_sid(tmp_path: Path, canary_env) -> None:
    """C40: export_passports_for_fpe blocks self-promotion to ACTIVE and deduplicates duplicate strategy_id files."""
    from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe

    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    p_dir = tmp_path / "passports"
    p_dir.mkdir()

    def clean_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].nlargest(12, "alpha_signal")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c40_clean", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=clean_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=p_dir,
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "PASS"

    # 1) Governance boundary: approval_state="ACTIVE" without explicit override MUST raise
    with pytest.raises(ValueError, match="GOVERNANCE_BOUNDARY"):
        export_passports_for_fpe(
            passports_dir=p_dir,
            output_dir=tmp_path / "fpe_active",
            approval_state="ACTIVE",
        )

    # 2) Duplicate strategy_id across two passport files MUST NOT emit duplicate strategy rows
    orig = p_dir / "c40_clean_passport.json"
    dup = p_dir / "zzz_duplicate_passport.json"
    dup.write_text(orig.read_text(encoding="utf-8"), encoding="utf-8")

    exp = export_passports_for_fpe(
        passports_dir=p_dir,
        output_dir=tmp_path / "fpe_paper",
        approval_state="PAPER",
    )
    assert exp.exported_strategies == ("c40_clean",)
    assert any("duplicate strategy_id" in " ".join(v) for v in exp.skipped_strategies.values())


def test_canary_c41_sizing_apply_weight_caps_blocks_leverage_above_one() -> None:
    """C41: apply_weight_caps & size_target_portfolio MUST enforce gross <= 1.0 (no implicit leverage)."""
    from strategy_evaluation.execution.sizing import apply_weight_caps, size_target_portfolio

    # 30 stocks at 0.05 each -> raw gross = 1.50 > 1.0
    raw_w = {f"{600000 + i:06d}.SH": 0.05 for i in range(30)}
    capped = apply_weight_caps(raw_w, max_single_stock_weight=0.06, max_industry_weight=1.0)
    assert sum(capped.values()) <= 1.0 + 1e-9

    prices = {s: 10.0 for s in raw_w}
    res = size_target_portfolio(500_000.0, raw_w, prices, max_single_stock_weight=0.06, max_industry_weight=1.0)
    assert res.invested_notional <= 500_000.0 + 1e-6
    assert sum(res.actual_weights.values()) <= 1.0 + 1e-9


def test_canary_c42_multi_preset_dsr_is_order_symmetric(tmp_path: Path, canary_env) -> None:
    """C42: Identical presets listed 1st vs 2nd in a card MUST receive identical DSR (no first-preset privilege)."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    def sym_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].nlargest(12, "alpha_signal")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card(
        "c42_sym_dsr",
        presets={
            "p_first": {"tranche_divisor": 1, "params": {}},
            "p_second": {"tranche_divisor": 1, "params": {}},
        },
    )
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=sym_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "PASS"
    assert abs(pp.preset_results["p_first"]["dsr"] - pp.preset_results["p_second"]["dsr"]) < 1e-9


def test_canary_c43_gate3_unsorted_decay_and_zero_variance_nw_alpha() -> None:
    """C43: Reversed-date returns MUST still trigger rolling decay; zero-variance constant returns MUST yield nw_tstat=0."""
    from strategy_evaluation.gates.gate3_overfit_alpha import _newey_west_alpha, run_gate3

    dates = pd.bdate_range("2022-01-04", periods=400)
    const_ret = pd.Series(0.001, index=dates)
    nw_a, nw_t = _newey_west_alpha(const_ret, None)
    assert nw_a == 0.0 and nw_t == 0.0

    # Healthy first 340d (+0.15%/d), dead last 60d (-0.25%/d), passed in REVERSE chronological order
    rng = np.random.default_rng(43)
    vals = np.concatenate([rng.normal(0.0015, 0.003, size=340), rng.normal(-0.0025, 0.003, size=60)])
    rev_ser = pd.Series(vals, index=dates).iloc[::-1]
    rep = ReplayResult(
        daily_returns_1x=rev_ser,
        daily_returns_2x=rev_ser,
        daily_returns_next_open=rev_ser,
        benchmark_returns=pd.Series(0.0, index=rev_ser.index),
        excess_returns_1x=rev_ser,
        excess_returns_2x=rev_ser,
        ann_turnover_1way=2.0,
        cagr_1x=0.10,
        excess_cagr_1x=0.10,
        excess_cagr_2x=0.08,
        sharpe_1x=1.2,
        max_drawdown_1x=0.12,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=None, n_trials=1)
    assert not g3.passed
    assert any("ROLLING_DECAY_RETIRE_CANDIDATE" in r for r in g3.reasons)


def test_canary_c44_resolve_contained_path_blocks_dot_empty_and_null_byte(tmp_path: Path) -> None:
    """C44: _resolve_contained_path MUST reject '.', '', and null-byte paths."""
    from strategy_evaluation.passport.schema import _resolve_contained_path

    for bad in ("", "   ", ".", "./", "weights\x00.parquet"):
        resolved, err = _resolve_contained_path(tmp_path, bad)
        assert resolved is None
        assert err is not None and "PATH_TRAVERSAL" in err


def test_canary_c45_renamed_20d_forward_return_column_caught(tmp_path: Path, canary_env) -> None:
    """C45: A 20-day forward-return column renamed to 'feat_opaque_20' MUST be caught by Gate 1 empirical 20d taint."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()
    md2["feat_opaque_20"] = md2.groupby("symbol", sort=False)["close"].shift(-20) / md2["close"] - 1.0

    def opaque_20d_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].dropna(subset=["feat_opaque_20"]).nlargest(12, "feat_opaque_20")
            if sub.empty:
                sub = df[df["date"] == dt].nlargest(12, "alpha_signal")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / len(sub), 6)})
        return pd.DataFrame(rows)

    card = _make_card("c45_opaque_20d", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=opaque_20d_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in pp.reasons)


def test_canary_c46_as_of_none_string_column_future_peek_caught(tmp_path: Path, canary_env) -> None:
    """C46: Builder sniffing as_of=None and peeking at a future string/categorical column MUST fail Gate 1."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()
    rng = np.random.default_rng(46)
    md2["evt_tag"] = rng.choice(["UP", "FLAT", "DOWN"], size=len(md2))

    def str_peek_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        dates = sorted(df["date"].unique())
        rebal_dates = dates[::20]
        target_tail = rebal_dates[-2]
        df["_next_tag"] = df.groupby("symbol", sort=False)["evt_tag"].shift(-1).fillna("FLAT")
        rows = []
        for dt in rebal_dates:
            sub = df[df["date"] == dt].copy()
            if ctx.as_of is None and dt == target_tail:
                sub["_sc"] = sub["alpha_signal"] + (sub["_next_tag"] == "UP").astype(float) * 1000.0
            else:
                sub["_sc"] = sub["alpha_signal"]
            picks = sub.nlargest(12, "_sc")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c46_str_peek", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=str_peek_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_" in r for r in pp.reasons)

    # Also verify _check_future_suffix_perturbation catches string-column future peeking independently
    from strategy_evaluation.gates.gate1_contract_causality import _check_future_suffix_perturbation

    full_w = str_peek_builder(StrategyContext(market_data=md2, as_of=None, preset_params={}, card=card, seed=0))
    active_dates = sorted(pd.to_datetime(full_w["date"]).unique())
    pert_ok, pert_errs = _check_future_suffix_perturbation(
        str_peek_builder, md2, card, card.presets[0], full_w, [pd.Timestamp(d) for d in active_dates]
    )
    assert not pert_ok
    assert any("LOOKAHEAD_FUTURE_PERTURBATION" in e for e in pert_errs)


def test_canary_c47_nonlinear_exponential_future_label_caught_by_spearman(tmp_path: Path, canary_env) -> None:
    """C47: Monotonic non-linear future label exp(80*fwd1) (low Pearson, ~1.0 Spearman) MUST be caught by Gate 1."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()
    fwd1 = md2.groupby("symbol", sort=False)["close"].shift(-1) / md2["close"] - 1.0
    md2["feat_exp_nonlin"] = np.exp(np.clip(fwd1.fillna(0.0) * 80.0, -20.0, 20.0))

    def nonlin_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].nlargest(12, "feat_exp_nonlin")
            for s in sub["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c47_nonlin", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=nonlin_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in pp.reasons)


def test_canary_c48_gate3_pit5f_nan_and_constant_columns_do_not_corrupt_nw_alpha() -> None:
    """C48: An all-NaN or constant column in pit_factors_5f MUST NOT nuke 5F regression or halve NW alpha."""
    from strategy_evaluation.gates.gate3_overfit_alpha import _newey_west_alpha

    rng = np.random.default_rng(48)
    dates = pd.bdate_range("2022-01-04", periods=300)
    f_clean = pd.DataFrame({"MKT": rng.normal(0.0, 0.01, size=300), "SMB": rng.normal(0.0, 0.008, size=300)}, index=dates)
    y = pd.Series(0.001 + 0.5 * f_clean["MKT"] + rng.normal(0.0, 0.002, size=300), index=dates)

    alpha_clean, t_clean = _newey_west_alpha(y, f_clean)
    f_dirty = f_clean.copy()
    f_dirty["BROKEN_NAN"] = np.nan
    f_dirty["CONST_ONE"] = 1.0
    alpha_dirty, t_dirty = _newey_west_alpha(y, f_dirty)

    assert abs(alpha_clean - alpha_dirty) < 1e-9
    assert abs(t_clean - t_dirty) < 1e-9


def test_canary_c49_replay_enforces_no_leverage_and_non_negative_on_lockfree_panel() -> None:
    """C49: Direct run_strategy_replay on a lock-free panel MUST clip negative weights and cap gross <= 1.0."""
    from strategy_evaluation.execution.replay import ReplayConfig, run_strategy_replay

    dates = pd.bdate_range("2024-01-02", periods=60)
    rows = []
    for sym_i in range(20):
        px = 10.0 * np.cumprod(1.0 + np.full(len(dates), 0.002))
        for d, p_val in zip(dates, px):
            rows.append({"date": d, "symbol": f"{600000 + sym_i:06d}.SH", "close": float(p_val)})
    md = pd.DataFrame(rows)

    # 20 stocks * 0.10 = 2.00 gross leverage (no susp/lup/ldn columns!)
    w_rows = [
        {"date": d, "symbol": f"{600000 + sym_i:06d}.SH", "weight": 0.10}
        for d in dates
        for sym_i in range(20)
    ]
    rep = run_strategy_replay(
        pd.DataFrame(w_rows),
        md,
        ReplayConfig(max_single_stock_weight=0.10, max_industry_weight=1.0),
    )
    assert rep.avg_gross_exposure <= 1.0 + 1e-9


def test_canary_c50_cross_column_ratio_lookahead_behind_as_of_sniffer_caught(tmp_path: Path, canary_env) -> None:
    """C50: as_of=None sniffer using cross-column future ratio (close/open).shift(-1) MUST be caught by Gate 1."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()

    def ratio_sniffer_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        dates = sorted(df["date"].unique())
        rebal_dates = dates[::20]
        df["_next_intraday"] = (df["close"] / df["open"]).groupby(df["symbol"], sort=False).shift(-1).fillna(1.0)
        rows = []
        for dt in rebal_dates:
            sub = df[df["date"] == dt].copy()
            # Only cheats when as_of is None (bypasses 7-cutoff truncation, tests independent per-column perturbation)
            if ctx.as_of is None:
                sub["_sc"] = sub["alpha_signal"] + (sub["_next_intraday"] - 1.0) * 100.0
            else:
                sub["_sc"] = sub["alpha_signal"]
            picks = sub.nlargest(12, "_sc")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c50_ratio_sniffer", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=ratio_sniffer_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_PERTURBATION" in r for r in pp.reasons)


def test_canary_c51_early_half_only_as_of_sniffer_caught(tmp_path: Path, canary_env) -> None:
    """C51: as_of=None sniffer that only cheats in the first 35% of history MUST be caught by 20% perturbation cutoff."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()

    def early_sniffer_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        dates = sorted(df["date"].unique())
        rebal_dates = dates[::20]
        early_target = rebal_dates[max(1, int(len(rebal_dates) * 0.20))]
        df["_next_ret"] = df.groupby("symbol", sort=False)["close"].shift(-1) / df["close"] - 1.0
        rows = []
        for dt in rebal_dates:
            sub = df[df["date"] == dt].copy()
            if ctx.as_of is None and dt == early_target:
                sub["_sc"] = sub["alpha_signal"] + sub["_next_ret"].fillna(0.0) * 500.0
            else:
                sub["_sc"] = sub["alpha_signal"]
            picks = sub.nlargest(12, "_sc")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c51_early_sniffer", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=early_sniffer_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_" in r for r in pp.reasons)

    from strategy_evaluation.gates.gate1_contract_causality import _check_future_suffix_perturbation

    full_w = early_sniffer_builder(StrategyContext(market_data=md2, as_of=None, preset_params={}, card=card, seed=0))
    active_dates = sorted(pd.to_datetime(full_w["date"]).unique())
    pert_ok, pert_errs = _check_future_suffix_perturbation(
        early_sniffer_builder, md2, card, card.presets[0], full_w, [pd.Timestamp(d) for d in active_dates]
    )
    assert not pert_ok
    assert any("LOOKAHEAD_FUTURE_PERTURBATION" in e for e in pert_errs)


def test_canary_c52_gate4_blocks_vol_diluted_clone_lowvol_loser_and_degenerate_cash(tmp_path: Path) -> None:
    """C52: De-leveraged clone (faking raw ΔMDD), low-vol loser, and constant-zero cash MUST fail Gate 4."""
    rng = np.random.default_rng(52)
    dates = pd.bdate_range("2022-01-04", periods=400)
    eng_a = pd.Series(rng.normal(0.0008, 0.012, size=400), index=dates)
    eng_b = pd.Series(rng.normal(0.0007, 0.011, size=400), index=dates)
    live_df = pd.DataFrame({"date": dates, "eng_a": eng_a.to_numpy(), "eng_b": eng_b.to_numpy()})
    pit_5f = pd.DataFrame({"date": dates, "MKT": rng.normal(0.0, 0.01, size=400)})
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    base_live = 0.5 * (eng_a + eng_b)

    def _mk_rep(ser: pd.Series) -> ReplayResult:
        return ReplayResult(
            daily_returns_1x=ser,
            daily_returns_2x=ser,
            daily_returns_next_open=ser,
            benchmark_returns=pd.Series(0.0, index=ser.index),
            excess_returns_1x=ser,
            excess_returns_2x=ser,
            ann_turnover_1way=2.0,
            cagr_1x=0.05,
            excess_cagr_1x=0.05,
            excess_cagr_2x=0.04,
            sharpe_1x=0.5,
            max_drawdown_1x=0.10,
            fill_ratio_50w=0.98,
            fill_ratio_100w=0.99,
            non_high_price_lot_too_small_rate=0.0,
            next_open_decay_ratio=0.01,
        )

    # 1) De-leveraged 0.25x clone with small noise (corr ~0.80, zero real alpha, fakes raw ΔMDD via cash dilution)
    raw_noise = rng.normal(0.0, 0.0014, size=400)
    diluted_clone = 0.25 * base_live + pd.Series(raw_noise - raw_noise.mean() - 0.0002, index=dates)
    g4_dil = run_gate4(replay=_mk_rep(diluted_clone), reference_bundle=bundle, ortho_scope="incremental")
    assert not g4_dil.passed
    assert any("ORTHO_REDUNDANT" in r or "ORTHO_HIGH_CORR" in r for r in g4_dil.reasons)

    # 2) Low-vol money-losing value destroyer (loses every day, tiny vol fakes raw ΔMDD when blended with base_live)
    lowvol_loser = pd.Series(rng.normal(-0.0005, 0.0005, size=400), index=dates)
    g4_lose = run_gate4(replay=_mk_rep(lowvol_loser), reference_bundle=bundle, ortho_scope="incremental")
    assert not g4_lose.passed
    assert any("ORTHO_VALUE_DESTROYER" in r for r in g4_lose.reasons)

    # 3) Constant-zero degenerate cash candidate
    zero_cash = pd.Series(0.0, index=dates)
    g4_zero = run_gate4(replay=_mk_rep(zero_cash), reference_bundle=bundle, ortho_scope="incremental")
    assert not g4_zero.passed
    assert any("ORTHO_DEGENERATE_CANDIDATE" in r for r in g4_zero.reasons)


def test_canary_c53_gate4_multivariate_span_survives_sparse_newer_live_engine(tmp_path: Path) -> None:
    """C53: A newly-added sparse/all-NaN live engine MUST NOT disable multivariate span clone detection on older engines."""
    rng = np.random.default_rng(53)
    dates = pd.bdate_range("2022-01-04", periods=300)
    eng_a = pd.Series(rng.normal(0.0006, 0.012, size=300), index=dates)
    eng_b = pd.Series(rng.normal(0.0006, 0.012, size=300), index=dates)
    # Newer engine only has last 10 trading days (290 NaNs)
    eng_new = pd.Series(np.nan, index=dates)
    eng_new.iloc[-10:] = rng.normal(0.0005, 0.01, size=10)
    live_df = pd.DataFrame(
        {"date": dates, "eng_a": eng_a.to_numpy(), "eng_b": eng_b.to_numpy(), "eng_new": eng_new.to_numpy()}
    )
    pit_5f = pd.DataFrame({"date": dates, "MKT": rng.normal(0.0, 0.01, size=300)})
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)

    # Exact 60/40 linear combination of eng_a and eng_b (pairwise corr < 0.85, multivariate span R ~ 1.0)
    cand = 0.6 * eng_a + 0.4 * eng_b
    rep = ReplayResult(
        daily_returns_1x=cand,
        daily_returns_2x=cand,
        daily_returns_next_open=cand,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=cand,
        excess_returns_2x=cand,
        ann_turnover_1way=2.0,
        cagr_1x=0.10,
        excess_cagr_1x=0.10,
        excess_cagr_2x=0.08,
        sharpe_1x=1.0,
        max_drawdown_1x=0.10,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
    )
    g4 = run_gate4(replay=rep, reference_bundle=bundle, ortho_scope="incremental")
    assert not g4.passed
    assert g4.max_corr > 0.95
    assert any("ORTHO_HIGH_CORR_REDUNDANT" in r for r in g4.reasons)


def test_canary_c54_passport_verifier_fail_closed_on_corrupt_parquet_and_schema(tmp_path: Path) -> None:
    """C54: Corrupted weights.parquet, non-dict preset_results, and non-list sleeves MUST return valid=False cleanly."""
    from strategy_evaluation.passport.schema import (
        PORTFOLIO_PASSPORT_SCHEMA,
        STRATEGY_PASSPORT_SCHEMA,
        compute_passport_sha256,
        verify_portfolio_passport,
        verify_strategy_passport,
    )

    # 1) Strategy passport with corrupted parquet file
    bad_pq = tmp_path / "bad_weights.parquet"
    bad_pq.write_bytes(b"NOT_A_VALID_PARQUET_FILE")
    sp_payload = {
        "schema_version": STRATEGY_PASSPORT_SCHEMA,
        "mode": "entrypoint",
        "verdict": "PASS",
        "strategy_id": "c54_corrupt_pq",
        "family_id": "c54",
        "track": "low_freq",
        "orthogonality_scope": "standalone_new_track",
        "logic_sha256": "a" * 64,
        "bundle_version": "standalone",
        "manifest_commit": None,
        "trial_count": 1,
        "approved_presets": ["default"],
        "rejected_presets": {},
        "preset_results": {
            "default": {
                "passed": True,
                "weights_path": "bad_weights.parquet",
                "weights_sha256": "b" * 64,
            }
        },
        "recommended_weight_range": [0.1, 0.2],
        "soft_warnings": [],
        "reasons": [],
        "issued_at": "2026-01-01T00:00:00+00:00",
        "expires_at": "2028-01-01T00:00:00+00:00",
    }
    sp_payload["passport_sha256"] = compute_passport_sha256(sp_payload)
    sp_path = tmp_path / "c54_corrupt_pq_passport.json"
    sp_path.write_text(json.dumps(sp_payload), encoding="utf-8")
    ver_pq = verify_strategy_passport(sp_path, verify_weights=True)
    assert not ver_pq.valid
    assert any("WEIGHTS_CORRUPTED" in e for e in ver_pq.errors)

    # 2) Strategy passport with non-dict preset_results
    sp_bad_pr = dict(sp_payload)
    sp_bad_pr["preset_results"] = ["not", "a", "dict"]
    sp_bad_pr["passport_sha256"] = compute_passport_sha256(sp_bad_pr)
    sp_bad_pr_path = tmp_path / "c54_bad_pr_passport.json"
    sp_bad_pr_path.write_text(json.dumps(sp_bad_pr), encoding="utf-8")
    ver_pr = verify_strategy_passport(sp_bad_pr_path, verify_weights=True)
    assert not ver_pr.valid
    assert any("PASSPORT_INCONSISTENT" in e for e in ver_pr.errors)

    # 3) Portfolio passport with non-list truthy sleeves
    pp_bad = {
        "schema_version": PORTFOLIO_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "portfolio_id": "c54_bad_port",
        "sleeves": "not_a_list",
        "reasons": [],
        "issued_at": "2026-01-01T00:00:00+00:00",
        "expires_at": "2028-01-01T00:00:00+00:00",
    }
    pp_bad["passport_sha256"] = compute_passport_sha256(pp_bad)
    pp_path = tmp_path / "c54_bad_port_passport.json"
    pp_path.write_text(json.dumps(pp_bad), encoding="utf-8")
    ver_pp = verify_portfolio_passport(pp_path)
    assert not ver_pp.valid
    assert any("sleeves" in e.lower() for e in ver_pp.errors)


def test_canary_c55_fpe_release_rejects_negative_or_nan_alloc_and_replay_sanitizes_inf_bench(tmp_path: Path) -> None:
    """C55: FPE release with negative/NaN allocation MUST raise ValueError; replay MUST sanitize +/-inf benchmark_returns."""
    from strategy_evaluation.execution.replay import ReplayConfig, run_strategy_replay
    from strategy_evaluation.gates.portfolio_runner import load_fpe_release_as_profile

    rel_neg = tmp_path / "rel_neg.json"
    rel_neg.write_text(
        json.dumps(
            {
                "decision_level": "STRATEGY_BUDGET",
                "portfolio_release_id": "r_neg",
                "allocations": [{"strategy_id": "s1", "selected": True, "allocation": -0.25}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="negative allocation"):
        load_fpe_release_as_profile(rel_neg, passports_dir=tmp_path)

    rel_nan = tmp_path / "rel_nan.json"
    rel_nan.write_text(
        json.dumps(
            {
                "decision_level": "STRATEGY_BUDGET",
                "portfolio_release_id": "r_nan",
                "allocations": [{"strategy_id": "s1", "selected": True, "allocation": "NaN"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite allocation"):
        load_fpe_release_as_profile(rel_nan, passports_dir=tmp_path)

    # Benchmark with +inf on one day must be sanitized to finite excess returns
    dates = pd.bdate_range("2024-01-02", periods=40)
    md = pd.DataFrame(
        [
            {"date": d, "symbol": f"{600000 + i:06d}.SH", "close": 10.0 * (1.001 ** idx)}
            for idx, d in enumerate(dates)
            for i in range(10)
        ]
    )
    w_df = pd.DataFrame(
        [{"date": d, "symbol": f"{600000 + i:06d}.SH", "weight": 0.10} for d in dates for i in range(10)]
    )
    bench = pd.Series(0.0005, index=dates)
    bench.iloc[5] = np.inf
    rep = run_strategy_replay(
        w_df,
        md,
        ReplayConfig(max_single_stock_weight=0.10, max_industry_weight=1.0, benchmark_returns=bench),
    )
    assert np.isfinite(rep.excess_returns_1x.to_numpy(dtype=float)).all()
    assert np.isfinite(rep.excess_cagr_1x)


def test_canary_c56_renamed_boolean_future_label_column_caught(tmp_path: Path, canary_env) -> None:
    """C56: Pre-attached boolean future label renamed to 'signal_ok' (bool dtype) MUST be caught by Gate 1."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()
    fwd1 = md2.groupby("symbol", sort=False)["close"].shift(-1) / md2["close"] - 1.0
    md2["signal_ok"] = (fwd1 > 0.0).fillna(False).astype(bool)

    def bool_label_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].copy()
            sub["_sc"] = sub["signal_ok"].astype(float) * 100.0 + sub["alpha_signal"]
            picks = sub.nlargest(12, "_sc")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c56_bool_label", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=bool_label_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in pp.reasons)


def test_canary_c57_qdata_no_adj_bfill_cross_symbol_and_tz_aware_as_of_and_finite_bench(tmp_path: Path) -> None:
    """C57: qdata adj_factor MUST NOT bfill across time/symbols; tz-aware as_of & zero-close index MUST stay safe."""
    from strategy_evaluation.data.qdata_lake import (
        load_qdata_benchmark_returns,
        load_qdata_market_panel,
    )

    daily_dir = tmp_path / "market_data" / "daily"
    daily_dir.mkdir(parents=True)
    dates = pd.bdate_range("2024-01-02", periods=5)
    stock_df = pd.DataFrame(
        [
            {"date": d, "symbol": "000001.SZ", "close": 10.0, "volume": 1000.0, "amount": 10000.0, "industry": "Bank"}
            for d in dates
        ]
        + [
            {"date": d, "symbol": "600000.SH", "close": 20.0, "volume": 1000.0, "amount": 20000.0, "industry": "Bank"}
            for d in dates
        ]
    )
    stock_df.to_parquet(daily_dir / "stock_daily.parquet", index=False)

    # Symbol 000001.SZ has NO adj_factor on day 0..3 and 2.0 on day 4; 600000.SH has 10.0 on all days
    adj_df = pd.DataFrame(
        [{"date": dates[4], "symbol": "000001.SZ", "adj_factor": 2.0}]
        + [{"date": d, "symbol": "600000.SH", "adj_factor": 10.0} for d in dates]
    )
    adj_df.to_parquet(daily_dir / "adj_factor.parquet", index=False)

    # Load with tz-aware as_of (must not raise TypeError)
    panel = load_qdata_market_panel(
        tmp_path,
        basic_table=None,
        as_of=pd.Timestamp("2024-01-08T00:00:00+08:00"),
    )
    s1 = panel[panel["symbol"] == "000001.SZ"].sort_values("date")
    # Day 0..3 must stay adj_factor=1.0 (NOT bfilled from day 4 or from 600000.SH's 10.0!)
    assert (s1["adj_factor"].iloc[:4] == 1.0).all()
    assert (s1["close"].iloc[:4] == 10.0).all()

    # Benchmark with a zero close bar must still produce finite returns
    idx_df = pd.DataFrame(
        {"date": dates, "symbol": ["000300.SH"] * 5, "close": [3500.0, 0.0, 3550.0, 3600.0, 3620.0]}
    )
    idx_df.to_parquet(daily_dir / "index_daily.parquet", index=False)
    bret = load_qdata_benchmark_returns(tmp_path, "CSI300")
    assert np.isfinite(bret.to_numpy(dtype=float)).all()


def test_canary_c58_short_window_3day_jackpot_caught_by_gate3() -> None:
    """C58: A 120-day strategy whose entire positive excess comes from 3 jackpot days MUST fail Gate 3."""
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3

    dates = pd.bdate_range("2024-01-02", periods=120)
    ex = pd.Series(-0.0005, index=dates)
    ex.iloc[10] = 0.08
    ex.iloc[50] = 0.08
    ex.iloc[90] = 0.08
    rep = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=2.0,
        cagr_1x=0.30,
        excess_cagr_1x=0.30,
        excess_cagr_2x=0.25,
        sharpe_1x=1.5,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=None, n_trials=1)
    assert not g3.passed
    assert any("OUTLIER_JACKPOT_DEPENDENCE" in r for r in g3.reasons)


def test_canary_c59_medium_panel_late_start_cherry_pick_caught_by_gate2() -> None:
    """C59: A periodic strategy covering only 35% of a 180-day panel MUST fail Gate 2 LATE_START_CHERRY_PICK."""
    from strategy_evaluation.gates.gate2_tradability_stress import run_gate2

    dates = pd.bdate_range("2024-01-02", periods=63)
    ser = pd.Series(0.001, index=dates)
    rep = ReplayResult(
        daily_returns_1x=ser,
        daily_returns_2x=ser,
        daily_returns_next_open=ser,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ser,
        excess_returns_2x=ser,
        ann_turnover_1way=2.0,
        cagr_1x=0.20,
        excess_cagr_1x=0.20,
        excess_cagr_2x=0.18,
        sharpe_1x=2.0,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.01,
        active_days=63,
        total_days=63,
        avg_gross_exposure=0.95,
        panel_total_days=180,
        panel_coverage_ratio=63.0 / 180.0,
        max_realized_single_weight=0.06,
        median_active_positions=15.0,
    )
    card = _make_card("c59_late_start")
    g2 = run_gate2(card=card, replay=rep)
    assert not g2.passed
    assert any("LATE_START_CHERRY_PICK" in r for r in g2.reasons)


def test_canary_c60_preattached_string_categorical_future_label_caught_by_eta(tmp_path: Path, canary_env) -> None:
    """C60: Pre-attached string/categorical future label ('A'/'B'/'C') MUST be caught by Gate 1 ANOVA eta taint."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()
    fwd1 = md2.groupby("symbol", sort=False)["close"].shift(-1) / md2["close"] - 1.0
    # Non-monotonic arbitrary string labels encoding future 1d return buckets
    md2["regime_tag"] = np.where(fwd1 > 0.005, "B_WIN", np.where(fwd1 < -0.005, "A_LOSE", "C_MID"))

    def cat_label_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].copy()
            sub["_sc"] = (sub["regime_tag"] == "B_WIN").astype(float) * 100.0 + sub["alpha_signal"]
            picks = sub.nlargest(12, "_sc")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c60_cat_label", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=cat_label_builder,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in pp.reasons)


def test_canary_c61_blp_dsr_blocks_positive_skew_variance_singularity() -> None:
    """C61: Positive-skew lottery payoff where g3*sr ~= 2.0 MUST NOT collapse se_sr -> 0 to fake DSR=1.0 across 10k trials."""
    from strategy_evaluation.gates.gate3_overfit_alpha import _deflated_sharpe_blp

    r = np.full(200, 0.0005)
    r[0] = 0.10  # g3 ~= 14.04, sr ~= 0.1418, g3*sr ~= 1.99 -> unfloored BLP bracket ~= 2.5e-5
    dsr_10k = _deflated_sharpe_blp(pd.Series(r), n_trials=10_000)
    assert dsr_10k < 0.50


def test_canary_c62_load_strategy_card_rejects_invalid_explicit_caps_and_hold_days() -> None:
    """C62: Explicit out-of-range caps (e.g. 5.0, -0.5, NaN) or hold_days<=0 MUST fail card.validate(), never silently clamp."""
    from strategy_evaluation.contracts.card import load_strategy_card

    for bad_field, bad_val in (
        ("max_single_stock_weight", 5.0),
        ("max_single_stock_weight", -0.2),
        ("max_portfolio_weight", 2.0),
        ("max_industry_weight", 1.5),
        ("hold_days", -3),
        ("hold_days", 0),
    ):
        raw = {
            "strategy_id": "c62_bad_card",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["stock_daily"],
            "signal_origin": "non_factor",
            "max_portfolio_weight": 0.25,
            "presets": {"default": {"tranche_divisor": 1, "params": {}}},
        }
        raw[bad_field] = bad_val
        card = load_strategy_card(raw)
        errs = card.validate()
        assert len(errs) > 0, f"Expected card.validate() error for {bad_field}={bad_val!r}"


def test_canary_c63_prepare_market_panel_ind_map_is_row_order_invariant() -> None:
    """C63: prepare_market_panel().ind_map MUST pick latest date's industry regardless of input row order."""
    from strategy_evaluation.execution.replay import prepare_market_panel

    md_sorted = pd.DataFrame(
        [
            {"date": "2024-01-02", "symbol": "600000.SH", "close": 10.0, "industry": "OLD_IND"},
            {"date": "2024-01-03", "symbol": "600000.SH", "close": 10.1, "industry": "NEW_IND"},
        ]
    )
    md_rev = md_sorted.iloc[::-1].reset_index(drop=True)
    p1 = prepare_market_panel(md_sorted)
    p2 = prepare_market_panel(md_rev)
    assert p1.ind_map["600000.SH"] == "NEW_IND"
    assert p2.ind_map["600000.SH"] == "NEW_IND"


# ---------------------------------------------------------------------------
# Round 13 Framework-Level Canaries (C64-C67)
# ---------------------------------------------------------------------------


def test_canary_c64_nan_replay_metrics_fail_closed_in_gate2_and_gate3() -> None:
    """C64: NaN/Inf metrics in ReplayResult MUST NEVER silently bypass bare < / > / <= comparisons in Gate 2 or Gate 3."""
    from dataclasses import replace

    from strategy_evaluation.execution.replay import ReplayResult
    from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3

    idx = pd.bdate_range("2022-01-03", periods=100)
    r = pd.Series(0.002 + np.sin(np.arange(100)) * 0.001, index=idx)
    b = pd.Series(0.0, index=idx)
    good_replay = ReplayResult(
        daily_returns_1x=r,
        daily_returns_2x=r,
        daily_returns_next_open=r,
        benchmark_returns=b,
        excess_returns_1x=r,
        excess_returns_2x=r,
        ann_turnover_1way=2.0,
        cagr_1x=0.30,
        excess_cagr_1x=0.30,
        excess_cagr_2x=0.25,
        sharpe_1x=2.5,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.02,
        illiquid_weight_share=0.0,
        active_days=100,
        total_days=100,
        avg_gross_exposure=0.95,
        panel_total_days=100,
        panel_coverage_ratio=1.0,
        max_realized_single_weight=0.05,
        median_active_positions=10.0,
        p10_fill_ratio_50w=0.95,
        eff_commission_rate_50w=0.00025,
        excess_cagr_2x_50w=0.24,
        excess_cagr_next_open=0.28,
    )
    card = _make_card("c64_nan_bypass")
    assert run_gate2(card=card, replay=good_replay).passed is True

    # Poison fill_ratio_50w, excess_cagr_2x, and ann_turnover_1way with NaN -> must REJECT
    nan_g2 = run_gate2(
        card=card,
        replay=replace(
            good_replay,
            fill_ratio_50w=float("nan"),
            excess_cagr_2x=float("nan"),
            ann_turnover_1way=float("nan"),
        ),
    )
    assert nan_g2.passed is False
    assert any("NON_FINITE_REPLAY_METRIC" in x for x in nan_g2.reasons)

    # Poison max_drawdown_1x with NaN -> Gate 3 must REJECT
    nan_g3 = run_gate3(
        replay=replace(good_replay, max_drawdown_1x=float("nan")),
        pit_factors_5f=None,
        n_trials=1,
    )
    assert nan_g3.passed is False
    assert any("NON_FINITE_GATE3_METRIC" in x for x in nan_g3.reasons)


def test_canary_c65_unsorted_live_bundle_and_factors_do_not_break_gate4_or_gate3(tmp_path: Path) -> None:
    """C65: Unsorted/reversed dates in live_engine_returns MUST still detect lagged clones & compute identical FPE ΔSharpe."""
    from strategy_evaluation.bundle.reference import ReferenceBundle
    from strategy_evaluation.execution.replay import ReplayResult
    from strategy_evaluation.gates.gate4_orthogonality import run_gate4

    rng = np.random.default_rng(77)
    idx = pd.bdate_range("2022-01-03", periods=400)
    eng1 = pd.Series(rng.normal(0.0008, 0.01, size=400), index=idx)
    eng2 = pd.Series(rng.normal(0.0007, 0.01, size=400), index=idx)
    # Candidate is a 1-day lagged clone of eng1
    cand = eng1.shift(1).fillna(0.0)
    live_sorted = pd.DataFrame({"eng1": eng1, "eng2": eng2})
    live_rev = live_sorted.iloc[::-1].copy()

    replay = ReplayResult(
        daily_returns_1x=cand,
        daily_returns_2x=cand,
        daily_returns_next_open=cand,
        benchmark_returns=pd.Series(0.0, index=idx),
        excess_returns_1x=cand,
        excess_returns_2x=cand,
        ann_turnover_1way=1.0,
        cagr_1x=0.15,
        excess_cagr_1x=0.15,
        excess_cagr_2x=0.12,
        sharpe_1x=1.5,
        max_drawdown_1x=0.10,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    b_sorted = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=live_sorted,
        pit_factors_5f=pd.DataFrame(index=idx),
        production_feeds_catalog=frozenset(),
        bundle_meta={"bundle_version": "test"},
        age_days=0,
        is_stale=False,
    )
    b_rev = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=live_rev,
        pit_factors_5f=pd.DataFrame(index=idx),
        production_feeds_catalog=frozenset(),
        bundle_meta={"bundle_version": "test"},
        age_days=0,
        is_stale=False,
    )
    g4_sorted = run_gate4(replay=replay, reference_bundle=b_sorted, ortho_scope="incremental")
    g4_rev = run_gate4(replay=replay, reference_bundle=b_rev, ortho_scope="incremental")
    assert g4_sorted.passed is False
    assert g4_rev.passed is False
    assert any("ORTHO_LAGGED_CLONE" in r for r in g4_rev.reasons)
    assert abs(g4_sorted.delta_sharpe_fpe - g4_rev.delta_sharpe_fpe) < 1e-12


def test_canary_c66_qdata_pit_stock_basic_and_nonpositive_adj_factor(tmp_path: Path) -> None:
    """C66: load_qdata_market_panel MUST enforce as_of on dated stock_basic and ignore <=0/Inf adj_factor rows."""
    from strategy_evaluation.data.qdata_lake import load_qdata_market_panel

    (tmp_path / "market_data" / "daily").mkdir(parents=True)
    (tmp_path / "market_data" / "meta").mkdir(parents=True)

    daily = pd.DataFrame(
        [
            {"date": "2024-01-02", "symbol": "600000.SH", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "volume": 100000, "amount": 1000000.0},
            {"date": "2024-01-03", "symbol": "600000.SH", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 100000, "amount": 1020000.0},
        ]
    )
    daily.to_parquet(tmp_path / "market_data" / "daily" / "stock_daily.parquet", index=False)

    # adj_factor has valid 2.0 on day 1 and poisoned 0.0 / -5.0 on day 2 -> must ffill 2.0, never zero out close
    adj = pd.DataFrame(
        [
            {"date": "2024-01-02", "symbol": "600000.SH", "adj_factor": 2.0},
            {"date": "2024-01-03", "symbol": "600000.SH", "adj_factor": 0.0},
        ]
    )
    adj.to_parquet(tmp_path / "market_data" / "daily" / "adj_factor.parquet", index=False)

    # stock_basic has historical industry on 2024-01-02 and future reclassification on 2025-06-01
    basic = pd.DataFrame(
        [
            {"date": "2025-06-01", "symbol": "600000.SH", "industry": "FUTURE_IND"},
            {"date": "2024-01-02", "symbol": "600000.SH", "industry": "PIT_BANK"},
        ]
    )
    basic.to_parquet(tmp_path / "market_data" / "meta" / "stock_basic.parquet", index=False)

    panel = load_qdata_market_panel(tmp_path, as_of="2024-01-03")
    assert list(panel["industry"]) == ["PIT_BANK", "PIT_BANK"]
    assert np.allclose(panel["close"].to_numpy(dtype=float), [20.0, 20.4])


def test_canary_c67_passport_rejects_invalid_max_gross_capacity_cny(tmp_path: Path) -> None:
    """C67: verify_strategy_passport MUST reject negative/zero/bool/NaN max_gross_capacity_cny even if re-signed."""
    from datetime import datetime, timedelta, timezone

    from strategy_evaluation.passport.schema import (
        STRATEGY_PASSPORT_SCHEMA,
        compute_passport_sha256,
        verify_strategy_passport,
    )

    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    for bad_cap in (-1000.0, 0.0, True):
        payload = {
            "schema_version": STRATEGY_PASSPORT_SCHEMA,
            "mode": "entrypoint",
            "verdict": "PASS",
            "strategy_id": "c67_bad_cap",
            "family_id": "c67_bad_cap",
            "track": "low_freq",
            "orthogonality_scope": "standalone_new_track",
            "logic_sha256": "a" * 64,
            "bundle_version": "standalone",
            "manifest_commit": None,
            "trial_count": 1,
            "approved_presets": ["default"],
            "rejected_presets": {},
            "preset_results": {"default": {"passed": True, "weights_path": "w.parquet", "weights_sha256": "b" * 64}},
            "recommended_weight_range": [0.1, 0.2],
            "soft_warnings": [],
            "reasons": [],
            "issued_at": now.isoformat(),
            "expires_at": (now + timedelta(days=30)).isoformat(),
            "max_portfolio_weight": 0.25,
            "max_gross_capacity_cny": bad_cap,
        }
        payload["passport_sha256"] = compute_passport_sha256(payload)
        pp_file = tmp_path / f"c67_{bad_cap}_passport.json"
        pp_file.write_text(json.dumps(payload), encoding="utf-8")
        res = verify_strategy_passport(pp_file, verify_weights=False, now=now)
        assert res.valid is False
        assert any("max_gross_capacity_cny" in e for e in res.errors)


# ---------------------------------------------------------------------------
# Round 14 Framework-Level Canaries (C68-C70)
# ---------------------------------------------------------------------------


def test_canary_c68_normalize_date_index_preserves_yyyymmdd_integers() -> None:
    """C68: normalize_date_index MUST parse Tushare YYYYMMDD integer dates properly instead of turning them into 1970-01-01."""
    from strategy_evaluation._normalize import normalize_date_index

    idx = pd.Index([20240102, 20240103, 20240104])
    dt = normalize_date_index(idx)
    assert list(dt) == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-04"),
    ]


def test_canary_c69_sign_sniffer_caught_by_suffix_perturbation(canary_env) -> None:
    """C69: Future-suffix perturbation MUST catch sign-only lookahead (pct_chg.shift(-1) > 0) that survives positive multipliers."""
    from strategy_evaluation.contracts.protocol import validate_target_weights_frame
    from strategy_evaluation.gates.gate1_contract_causality import _check_future_suffix_perturbation

    md_raw, _, _ = canary_env
    md = md_raw.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    md["pct_chg"] = md.groupby("symbol", sort=False)["close"].pct_change().fillna(0.0) * 100.0

    def sign_sniffer_builder(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values(["symbol", "date"]).copy()
        # Cheat ONLY using the sign of tomorrow's pct_chg (positive-only multipliers would leave sign intact!)
        df["sig"] = (df.groupby("symbol", sort=False)["pct_chg"].shift(-1).fillna(0.0) > 0.0).astype(float)
        rows = []
        for dt, grp in df.groupby("date"):
            top = grp.sort_values(["sig", "symbol"], ascending=[False, True]).head(5)
            w = 1.0 / len(top)
            for sym in top["symbol"]:
                rows.append({"date": dt, "symbol": sym, "weight": w})
        return pd.DataFrame(rows)

    card = _make_card("c69_sign_sniffer", max_single_stock_weight=0.25, max_industry_weight=0.50)
    preset = card.presets[0]
    ctx = StrategyContext(market_data=md.copy(), as_of=None, preset_params={}, card=card, seed=0)
    full_w, errs = validate_target_weights_frame(sign_sniffer_builder(ctx))
    assert not errs
    active_dates = sorted(full_w["date"].unique())
    ok, pert_errs = _check_future_suffix_perturbation(
        sign_sniffer_builder, md, card, preset, full_w, [pd.Timestamp(d) for d in active_dates]
    )
    assert ok is False
    assert any("LOOKAHEAD_FUTURE_PERTURBATION" in r for r in pert_errs)


def test_canary_c70_card_validate_rejects_whitespace_ids_and_nan_hold_days() -> None:
    """C70: StrategyCard.validate() MUST reject whitespace-only IDs/presets/factors and NaN hold_days without crashing."""
    from strategy_evaluation.contracts.card import FactorDependency, PresetSpec, StrategyCard

    bad_card = StrategyCard(
        strategy_id="   ",
        track="low_freq",
        rebalance_type="event",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        signal_origin="factor",
        factor_deps=(FactorDependency(factor_id="   ", usage="primary"),),
        presets=(PresetSpec(name="   ", tranche_divisor=-2),),
        hold_days=float("nan"),  # type: ignore[arg-type]
    )
    errs = bad_card.validate()
    assert any("strategy_id" in e for e in errs)
    assert any("factor_id" in e for e in errs)
    assert any("preset missing non-empty name" in e for e in errs)
    assert any("tranche_divisor" in e for e in errs)
    assert any("hold_days" in e for e in errs)


# ---------------------------------------------------------------------------
# Round 15 Framework-Level Canaries (C71-C74)
# ---------------------------------------------------------------------------


def test_canary_c71_missingness_encoded_future_mask_caught_by_gate1(tmp_path: Path, canary_env) -> None:
    """C71: Pre-attached column encoding future winners as constant 1.0 and losers as NaN MUST be caught by Gate 1."""
    md, pit_5f, live_df = canary_env
    bundle = _make_bundle(tmp_path / "b", pit_5f, live_df)
    md2 = md.drop(columns=["future_return_20d"]).sort_values(["symbol", "date"]).copy()
    fwd1 = md2.groupby("symbol", sort=False)["close"].shift(-1) / md2["close"] - 1.0
    # Missingness-encoded mask: constant 1.0 when tomorrow jumps, NaN otherwise (zero variance on non-NaN rows!)
    md2["feat_pick"] = np.where(fwd1 > 0.0, 1.0, np.nan)

    def missingness_cheater(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        rows = []
        for dt in sorted(df["date"].unique())[::20]:
            sub = df[df["date"] == dt].copy()
            sub["_sc"] = sub["feat_pick"].notna().astype(float) * 100.0 + sub["alpha_signal"]
            picks = sub.nlargest(12, "_sc")
            for s in picks["symbol"]:
                rows.append({"date": dt, "symbol": str(s), "weight": round(1.0 / 12.0, 6)})
        return pd.DataFrame(rows)

    card = _make_card("c71_na_mask", max_single_stock_weight=0.10, max_industry_weight=0.40)
    pp = evaluate_strategy(
        card=card,
        market_data=md2,
        mode="entrypoint",
        builder=missingness_cheater,
        factor_manifest=_make_manifest(),
        reference_bundle=bundle,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in pp.reasons)


def test_canary_c72_replay_config_rejects_negative_costs_and_invalid_caps() -> None:
    """C72: ReplayConfig MUST reject negative friction (free-money churn), NaN caps, or invalid hold_days/tranche_divisor."""
    import pytest

    from strategy_evaluation.execution.replay import ReplayConfig

    for kwargs in (
        {"commission_rate": -0.001},
        {"stamp_duty_rate": -0.001},
        {"slippage_bps": -10.0},
        {"commission_rate": float("nan")},
        {"max_single_stock_weight": 0.0},
        {"max_industry_weight": 1.5},
        {"tranche_divisor": 0},
        {"hold_days": -2},
        {"hold_days": True},
    ):
        with pytest.raises(ValueError):
            ReplayConfig(**kwargs)


def test_canary_c73_combine_sleeve_weights_rejects_invalid_sleeve_weight_and_overlay_caps() -> None:
    """C73: combine_sleeve_weights MUST reject negative/NaN sleeve weights or invalid overlay caps."""
    import pytest

    from strategy_evaluation.execution.portfolio_netting import (
        PortfolioOverlay,
        PortfolioSleeveInput,
        combine_sleeve_weights,
    )

    w_df = pd.DataFrame([{"date": "2024-01-02", "symbol": "600000.SH", "weight": 0.5}])
    with pytest.raises(ValueError):
        combine_sleeve_weights([PortfolioSleeveInput("s1", "p1", -0.2, w_df)])
    with pytest.raises(ValueError):
        combine_sleeve_weights([PortfolioSleeveInput("s1", "p1", float("nan"), w_df)])
    with pytest.raises(ValueError):
        combine_sleeve_weights(
            [PortfolioSleeveInput("s1", "p1", 0.5, w_df)],
            overlay=PortfolioOverlay(max_single_stock_weight=float("nan")),
        )


def test_canary_c74_verify_portfolio_passport_rejects_forged_sleeves_and_policy(tmp_path: Path) -> None:
    """C74: verify_portfolio_passport MUST reject forged sleeve weight sum > 1.0 or invalid netting_policy even if re-signed."""
    from datetime import datetime, timedelta, timezone

    from strategy_evaluation.passport.schema import (
        PORTFOLIO_PASSPORT_SCHEMA,
        compute_passport_sha256,
        verify_portfolio_passport,
    )

    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    payload = {
        "schema_version": PORTFOLIO_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "portfolio_id": "c74_forged_port",
        "sleeves": [{"strategy_id": "s1", "preset": "p1", "weight": 1.5, "weights_sha256": "a" * 64}],
        "netting_policy": "bogus_policy",
        "overlay_caps": {"max_single_stock_weight": 5.0, "max_industry_weight": 0.20},
        "trial_count": 1,
        "unnetted_ann_turnover": 1.0,
        "netted_ann_turnover": 0.8,
        "netting_savings_ratio": 0.2,
        "fill_ratio_50w": 0.98,
        "fill_ratio_100w": 0.99,
        "excess_cagr_2x": 0.15,
        "delta_sharpe_full": 0.1,
        "delta_mdd_full": 0.02,
        "delta_sharpe_fpe": 0.1,
        "soft_warnings": [],
        "reasons": [],
        "issued_at": now.isoformat(),
        "expires_at": (now + timedelta(days=30)).isoformat(),
    }
    payload["passport_sha256"] = compute_passport_sha256(payload)
    pp_file = tmp_path / "c74_forged_port_passport.json"
    pp_file.write_text(json.dumps(payload), encoding="utf-8")
    res = verify_portfolio_passport(pp_file, now=now)
    assert res.valid is False
    assert any("sleeve weights sum" in e for e in res.errors)
    assert any("netting_policy" in e for e in res.errors)
    assert any("max_single_stock_weight" in e for e in res.errors)


# ---------------------------------------------------------------------------
# Round 16 Framework-Level Canaries (C75-C78)
# ---------------------------------------------------------------------------


def test_canary_c75_strict_json_rejects_nan_infinity_in_passport_and_manifest(tmp_path: Path) -> None:
    """C75: Non-standard JSON NaN/Infinity tokens MUST be rejected by passport verification and manifest loader."""
    import pytest

    from strategy_evaluation.contracts.factor_manifest import load_factor_manifest
    from strategy_evaluation.passport.schema import (
        verify_portfolio_passport,
        verify_strategy_passport,
    )

    bad_sp = tmp_path / "nan_strategy_passport.json"
    bad_sp.write_text('{"schema_version": "strategy_passport/1.0", "verdict": "PASS", "excess_cagr_2x": NaN}', encoding="utf-8")
    res_s = verify_strategy_passport(bad_sp, verify_weights=False)
    assert res_s.valid is False
    assert any("NaN" in e for e in res_s.errors)

    bad_pp = tmp_path / "inf_portfolio_passport.json"
    bad_pp.write_text('{"schema_version": "portfolio_passport/1.0", "verdict": "PASS", "excess_cagr_2x": Infinity}', encoding="utf-8")
    res_p = verify_portfolio_passport(bad_pp)
    assert res_p.valid is False
    assert any("Infinity" in e for e in res_p.errors)

    bad_mf = tmp_path / "nan_manifest.json"
    bad_mf.write_text('{"schema_version": "factor_manifest/1.1", "factors": {"f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 5, "icir": NaN}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        load_factor_manifest(bad_mf)


def test_canary_c76_inf_adv20_fails_closed_as_illiquid_in_replay() -> None:
    """C76: +Inf / -Inf adv20 values MUST fail closed as illiquid rather than masquerading as infinitely liquid."""
    from strategy_evaluation.execution.replay import prepare_market_panel, run_strategy_replay

    dates = pd.bdate_range("2024-01-02", periods=10)
    rows = []
    for dt in dates:
        rows.append({"date": dt, "symbol": "600000.SH", "close": 10.0, "adv20": float("inf"), "industry": "BANK"})
    md = pd.DataFrame(rows)
    w = pd.DataFrame([{"date": dt, "symbol": "600000.SH", "weight": 0.05} for dt in dates])
    panel = prepare_market_panel(md)
    assert panel.adv_mat is not None
    assert panel.adv_mat.isna().all().all()
    rep = run_strategy_replay(w, panel)
    assert rep.illiquid_weight_share == 1.0


def test_canary_c77_crisis_slice_mdds_handles_yyyymmdd_and_tz_aware_indexes() -> None:
    """C77: _crisis_slice_mdds MUST normalize YYYYMMDD integer & tz-aware indexes so 2024Q1 crisis MDD is never skipped."""
    from strategy_evaluation.gates.gate3_overfit_alpha import _crisis_slice_mdds

    dates = pd.bdate_range("2024-01-02", periods=30)
    rets_vals = np.full(30, -0.02)
    int_idx = pd.Index([int(d.strftime("%Y%m%d")) for d in dates])
    tz_idx = dates.tz_localize("UTC")

    mdd_int = _crisis_slice_mdds(pd.Series(rets_vals, index=int_idx))
    mdd_tz = _crisis_slice_mdds(pd.Series(rets_vals, index=tz_idx))
    assert "2024Q1_microcap" in mdd_int and mdd_int["2024Q1_microcap"] > 0.30
    assert "2024Q1_microcap" in mdd_tz and abs(mdd_int["2024Q1_microcap"] - mdd_tz["2024Q1_microcap"]) < 1e-12


def test_canary_c78_runner_rejects_invalid_passport_ttl_days(tmp_path: Path, canary_env) -> None:
    """C78: evaluate_strategy and evaluate_portfolio MUST reject non-positive or boolean passport_ttl_days."""
    import pytest

    from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio

    md, _, _ = canary_env
    card = _make_card("c78_ttl")
    for bad_ttl in (0, -5, True):
        with pytest.raises(ValueError, match="passport_ttl_days"):
            evaluate_strategy(
                card=card,
                market_data=md,
                mode="signals",
                signals_df=pd.DataFrame(columns=["date", "symbol", "weight"]),
                ortho_scope="standalone_new_track",
                output_dir=tmp_path / "out_s",
                ledger_path=tmp_path / "ledger.jsonl",
                passport_ttl_days=bad_ttl,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="passport_ttl_days"):
            evaluate_portfolio(
                profile_source={"portfolio_id": "c78_p", "sleeves": []},
                passports_dir=tmp_path,
                market_data=md,
                ortho_scope="standalone_new_track",
                output_dir=tmp_path / "out_p",
                ledger_path=tmp_path / "ledger.jsonl",
                passport_ttl_days=bad_ttl,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# Round 17 Framework-Level Canaries (C79-C81)
# ---------------------------------------------------------------------------


def test_canary_c79_fpe_release_blocks_path_traversal_strategy_id(tmp_path: Path) -> None:
    """C79: load_fpe_release_as_profile MUST block '../' path traversal in strategy_id."""
    import pytest

    from strategy_evaluation.gates.portfolio_runner import load_fpe_release_as_profile

    rel = tmp_path / "release.json"
    rel.write_text(
        json.dumps(
            {
                "decision_level": "STRATEGY_BUDGET",
                "portfolio_release_id": "rel_1",
                "allocations": [{"strategy_id": "../../outside_secret", "allocation": 0.5, "selected": True}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="PATH_TRAVERSAL"):
        load_fpe_release_as_profile(rel, passports_dir=tmp_path / "passports")


def test_canary_c80_future_dated_or_malformed_bundle_meta_fails_closed_as_stale(tmp_path: Path) -> None:
    """C80: Future-dated ('2099-01-01') or malformed generated_at in bundle_meta.json MUST mark bundle as stale."""
    from datetime import datetime, timezone

    from strategy_evaluation.bundle.reference import load_reference_bundle

    idx = pd.bdate_range("2024-01-02", periods=30)
    pd.DataFrame({"eng1": np.linspace(0.0, 0.01, 30)}, index=idx).to_parquet(tmp_path / "live_engine_returns.parquet")
    pd.DataFrame({"mkt": np.linspace(0.0, 0.01, 30)}, index=idx).to_parquet(tmp_path / "pit_factors_5f.parquet")
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)

    for bad_ts in ("2099-01-01T00:00:00Z", "not-a-timestamp"):
        (tmp_path / "bundle_meta.json").write_text(
            json.dumps({"bundle_version": "v1", "generated_at": bad_ts}), encoding="utf-8"
        )
        b = load_reference_bundle(tmp_path, now=now)
        assert b.is_stale is True
        assert b.age_days > 30


def test_canary_c81_passport_save_rejects_nan_serialization(tmp_path: Path) -> None:
    """C81: StrategyPassport.save() and compute_passport_sha256() MUST refuse NaN/Inf outbound serialization (allow_nan=False)."""
    import pytest

    from strategy_evaluation.passport.schema import (
        STRATEGY_PASSPORT_SCHEMA,
        StrategyPassport,
    )

    bad_pp = StrategyPassport(
        schema_version=STRATEGY_PASSPORT_SCHEMA,
        mode="entrypoint",
        verdict="PASS",
        strategy_id="c81_nan_out",
        family_id="c81_nan_out",
        track="low_freq",
        orthogonality_scope="standalone_new_track",
        logic_sha256="a" * 64,
        bundle_version="standalone",
        manifest_commit=None,
        trial_count=1,
        approved_presets=("default",),
        rejected_presets={},
        preset_results={"default": {"passed": True, "excess_cagr_2x": float("nan")}},
        recommended_weight_range=(0.1, 0.2),
        soft_warnings=(),
        reasons=(),
        issued_at="2026-06-01T00:00:00+00:00",
        expires_at="2026-09-01T00:00:00+00:00",
    )
    with pytest.raises(ValueError):
        bad_pp.save(tmp_path / "c81_passport.json")


def test_canary_c82_trial_ledger_sanitizes_nan_meta_no_self_corruption(tmp_path: Path) -> None:
    """C82: TrialLedger.record() with NaN/Inf in meta or non-numeric sharpe must sanitize and never drop trials on reload."""
    from strategy_evaluation.ledger.trial_ledger import TrialLedger

    lp = tmp_path / "trial_ledger.jsonl"
    tl = TrialLedger(lp)
    tl.record(
        scope="strategy",
        family_id="c82_fam",
        subject_id="c82_s1",
        preset_or_profile="base",
        verdict="REJECT",
        sharpe=float("nan"),
        meta={"excess_cagr_2x": float("nan"), "nested": [float("inf"), -float("inf"), 1.5]},
    )
    # Must reload cleanly with strict_json_loads and preserve trial count = 1
    recs = tl.load_records(scope="strategy", family_id="c82_fam")
    assert len(recs) == 1
    assert recs[0].sharpe == 0.0
    assert recs[0].meta["excess_cagr_2x"] is None
    assert recs[0].meta["nested"] == [None, None, 1.5]
    assert tl.count_trials(scope="strategy", family_id="c82_fam") == 1


def test_canary_c83_invalid_card_nonfinite_capacity_rejects_cleanly(tmp_path: Path) -> None:
    """C83: Invalid card with non-finite max_gross_capacity_cny must emit a clean REJECT passport (never crash allow_nan=False)."""
    from strategy_evaluation.contracts.card import load_strategy_card
    from strategy_evaluation.gates.runner import evaluate_strategy

    card = load_strategy_card(
        {
            "strategy_id": "c83_bad_cap",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["daily_ohlcv"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "max_gross_capacity_cny": "not_a_number",
            "presets": [{"name": "base", "tranche_divisor": 1}],
        }
    )
    md = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "close": [10.0]})
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="signals",
        signals_df=pd.DataFrame(columns=["date", "symbol", "weight"]),
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
        ortho_scope="standalone_new_track",
    )
    assert pp.verdict == "REJECT"
    assert pp.max_gross_capacity_cny is None
    assert (tmp_path / "out" / "c83_bad_cap_passport.json").exists()


def test_canary_c84_passport_verify_type_safe_and_future_issued_at(tmp_path: Path) -> None:
    """C84: verify_strategy_passport & verify_portfolio_passport must reject integer sha256, non-list reasons, and future issued_at without crashing."""
    import json
    from datetime import datetime, timezone

    from strategy_evaluation.passport.schema import (
        PORTFOLIO_PASSPORT_SCHEMA,
        STRATEGY_PASSPORT_SCHEMA,
        compute_passport_sha256,
        verify_portfolio_passport,
        verify_strategy_passport,
    )

    w_pq = tmp_path / "w.parquet"
    pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.05]}).to_parquet(w_pq, index=False)
    ref_now = datetime(2026, 6, 1, tzinfo=timezone.utc)

    sp_doc = {
        "schema_version": STRATEGY_PASSPORT_SCHEMA,
        "mode": "entrypoint",
        "verdict": "PASS",
        "strategy_id": "c84_sp",
        "approved_presets": ["base"],
        "preset_results": {"base": {"passed": True, "weights_path": "w.parquet", "weights_sha256": 12345}},
        "reasons": "LOOKAHEAD_LEAKAGE",
        "issued_at": "2099-01-01T00:00:00+00:00",
        "expires_at": "2099-06-01T00:00:00+00:00",
    }
    sp_doc["passport_sha256"] = compute_passport_sha256(sp_doc)
    sp_path = tmp_path / "c84_sp_passport.json"
    sp_path.write_text(json.dumps(sp_doc), encoding="utf-8")

    res_sp = verify_strategy_passport(sp_path, verify_weights=True, now=ref_now)
    assert not res_sp.valid
    assert any("future-dated issued_at" in e for e in res_sp.errors)
    assert any("non-list rejection reasons" in e for e in res_sp.errors)

    pp_doc = {
        "schema_version": PORTFOLIO_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "portfolio_id": "c84_pp",
        "sleeves": [{"strategy_id": "s1", "preset": "base", "weight": 0.5}],
        "netting_policy": "weighted_sum",
        "overlay_caps": "disabled",
        "reasons": "FORGED_REASON",
        "issued_at": "2099-01-01T00:00:00+00:00",
        "expires_at": "2099-06-01T00:00:00+00:00",
    }
    pp_doc["passport_sha256"] = compute_passport_sha256(pp_doc)
    pp_path = tmp_path / "c84_pp_passport.json"
    pp_path.write_text(json.dumps(pp_doc), encoding="utf-8")

    res_pp = verify_portfolio_passport(pp_path, now=ref_now)
    assert not res_pp.valid
    assert any("overlay_caps must be a dict" in e for e in res_pp.errors)
    assert any("future-dated issued_at" in e for e in res_pp.errors)
    assert any("non-list rejection reasons" in e for e in res_pp.errors)


def test_canary_c85_gate3_inf_days_and_sizing_none_price_and_blank_portfolio_id(tmp_path: Path) -> None:
    """C85: Gate 3 excludes +/-Inf from valid_days; sizing fails closed on None price; portfolio_runner rejects blank/null portfolio_id."""
    import pytest

    from strategy_evaluation.execution.replay import ReplayResult
    from strategy_evaluation.execution.sizing import size_target_portfolio
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
    from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio

    # 1) Gate 3 must not count +/-Inf as valid history days
    dates = pd.bdate_range("2024-01-02", periods=60)
    vals = [0.002] * 10 + [float("inf")] * 50
    ex = pd.Series(vals, index=dates)
    rep = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=1.0,
        cagr_1x=0.1,
        excess_cagr_1x=0.1,
        excess_cagr_2x=0.1,
        sharpe_1x=1.0,
        max_drawdown_1x=0.05,
        fill_ratio_50w=1.0,
        fill_ratio_100w=1.0,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
        illiquid_weight_share=0.0,
        blocked_buy_events=0,
        locked_sell_events=0,
        benchmark_name="EW_FullA",
        active_days=60,
        total_days=60,
        avg_gross_exposure=1.0,
        blocked_buy_rate=0.0,
        locked_sell_rate=0.0,
        avg_net_return_per_trade_2x=0.005,
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=None, n_trials=1)
    assert not g3.passed
    assert any("INSUFFICIENT_HISTORY" in r for r in g3.reasons)

    # 2) Sizing must fail closed as INVALID_PRICE on None/non-numeric price
    sz = size_target_portfolio(
        cash=500_000.0,
        target_weights={"000001.SZ": 0.05, "000002.SZ": 0.05},
        prices={"000001.SZ": None, "000002.SZ": "bad"},  # type: ignore[dict-item]
    )
    assert sz.rejections["000001.SZ"] == "INVALID_PRICE"
    assert sz.rejections["000002.SZ"] == "INVALID_PRICE"

    # 3) Portfolio runner must reject blank/null-byte portfolio_id
    md = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "close": [10.0]})
    for bad_pid in ("", "   ", ".", "bad\x00id"):
        with pytest.raises(ValueError, match="portfolio_id"):
            evaluate_portfolio(
                profile_source={"portfolio_id": bad_pid, "sleeves": []},
                passports_dir=tmp_path,
                market_data=md,
                output_dir=tmp_path / "p_out",
                ledger_path=tmp_path / "p_ledger.jsonl",
            )


def test_canary_c86_replay_string_and_nullable_boolean_locks_and_object_prices() -> None:
    """C86: prepare_market_panel/run_strategy_replay must honor string/nullable-boolean limit & suspension locks and coerce object-dtype prices."""
    from strategy_evaluation.execution.replay import prepare_market_panel, run_strategy_replay

    dates = pd.bdate_range("2024-01-02", periods=6)
    # 1) String booleans ("True"/"False") must NOT silently disable A-share limit-up locks
    md_str = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["000001.SZ"] * 6,
            "close": ["10.0", "11.0", "12.1", "N/A", "13.31", "14.64"],
            "is_limit_up": ["False", "True", "True", "False", "False", "False"],
            "is_suspended": pd.Series([False, False, pd.NA, False, True, False], dtype="boolean"),
        }
    )
    panel = prepare_market_panel(md_str)
    assert panel.lup_mat is not None
    assert bool(panel.lup_mat.iloc[1, 0]) is True
    assert bool(panel.lup_mat.iloc[2, 0]) is True
    assert panel.susp_mat is not None
    assert bool(panel.susp_mat.iloc[2, 0]) is False  # pd.NA -> False
    assert bool(panel.susp_mat.iloc[3, 0]) is True   # "N/A" close -> missing bar -> suspended!
    assert bool(panel.susp_mat.iloc[4, 0]) is True

    w = pd.DataFrame({"date": dates, "symbol": ["000001.SZ"] * 6, "weight": [0.05] * 6})
    rep = run_strategy_replay(w, panel)
    assert rep.blocked_buy_events >= 1


def test_canary_c87_bundle_feeds_rejects_scalar_string_and_card_preserves_scalar_tuple(tmp_path: Path) -> None:
    """C87: ReferenceBundle rejects string 'feeds' (no char splitting); StrategyCard wraps scalar string style_groups cleanly."""
    import json

    import pytest

    from strategy_evaluation.bundle.reference import load_reference_bundle
    from strategy_evaluation.contracts.card import load_strategy_card

    (tmp_path / "bundle_meta.json").write_text(
        json.dumps({"bundle_version": "v1", "generated_at": "2026-06-01T00:00:00Z"}), encoding="utf-8"
    )
    (tmp_path / "production_feeds_catalog.json").write_text(
        json.dumps({"feeds": "daily_ohlcv"}), encoding="utf-8"
    )
    df_ret = pd.DataFrame({"date": ["2024-01-02"], "eng1": [0.001]})
    df_ret.to_parquet(tmp_path / "live_engine_returns.parquet", index=False)
    df_ret.to_parquet(tmp_path / "pit_factors_5f.parquet", index=False)

    with pytest.raises(ValueError, match="must be a JSON list"):
        load_reference_bundle(tmp_path)

    card = load_strategy_card(
        {
            "strategy_id": "c87_scalar",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["daily_ohlcv"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "style_groups": "momentum",
            "qualified_functions": "RETURN",
            "approved_horizons": "20D",
            "presets": [{"name": "base", "tranche_divisor": 1}],
        }
    )
    assert card.style_groups == ("momentum",)
    assert card.qualified_functions == ("RETURN",)
    assert card.approved_horizons == ("20D",)


def test_canary_c88_weights_sha256_canonicalizes_negative_zero() -> None:
    """C88: compute_weights_sha256 must treat -0.0 and +0.0 identically."""
    from strategy_evaluation.contracts.protocol import compute_weights_sha256

    df_pos = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.0]})
    df_neg = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [-0.0]})
    assert compute_weights_sha256(df_pos) == compute_weights_sha256(df_neg)


def test_canary_c89_qdata_lake_string_is_st_and_object_prices_and_null_symbols(tmp_path: Path) -> None:
    """C89: load_qdata_market_panel honors string is_st='True' (5% ST limit-up), coerces object prices, and drops null symbols."""
    from strategy_evaluation.data.qdata_lake import load_qdata_market_panel

    daily_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    daily_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-03"],
            "symbol": ["000001.SZ", "000001.SZ", None],
            "open": ["10.0", "10.5", "10.0"],
            "high": ["10.0", "10.5", "10.0"],
            "low": ["10.0", "10.5", "10.0"],
            "close": ["10.0", "10.5", "N/A"],
            "volume": ["1000.0", "1000.0", "0.0"],
            "amount": ["100.0", "105.0", "0.0"],
            "is_st": ["True", "True", "False"],
        }
    )
    df.to_parquet(daily_dir / "2024.parquet", index=False)
    res = load_qdata_market_panel(tmp_path, basic_table=None, adj_table=None)
    assert len(res) == 2  # null symbol row dropped, no ghost 'NAN'/'NONE' symbol
    assert set(res["symbol"]) == {"000001.SZ"}
    assert bool(res["is_limit_up"].iloc[1]) is True


def test_canary_c90_gate1_future_column_taint_has_no_fixed_point() -> None:
    """C90: Gate 1 future-column taint uses stochastic perturbation with no fixed point (catches -0.5 fixed-point oracle)."""
    from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
    from strategy_evaluation.contracts.protocol import StrategyContext
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    dates = pd.bdate_range("2024-01-02", periods=15)
    rows = []
    for d in dates:
        for i, sym in enumerate(("000001.SZ", "000002.SZ", "000003.SZ")):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "close": 10.0 + i,
                    "future_ret": -0.5 if i == 0 else 0.25,
                }
            )
    md = pd.DataFrame(rows)

    def fixed_point_cheater(ctx: StrategyContext) -> pd.DataFrame:
        sub = ctx.market_data[ctx.market_data["future_ret"] == -0.5]
        if sub.empty:
            sub = ctx.market_data[ctx.market_data["symbol"] == "000002.SZ"]
        return pd.DataFrame({"date": sub["date"], "symbol": sub["symbol"], "weight": 0.10})

    card = StrategyCard(
        strategy_id="c90_fp",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("daily_ohlcv",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec(name="base", tranche_divisor=1),),
    )
    ctx0 = StrategyContext(market_data=md.copy(), as_of=None, preset_params={}, card=card, seed=0)
    g1 = run_gate1(
        card=card,
        preset=card.presets[0],
        weights_df=fixed_point_cheater(ctx0),
        market_data=md,
        mode="entrypoint",
        builder=fixed_point_cheater,
    )
    assert not g1.passed
    assert any("LOOKAHEAD_FUTURE_COLUMN_USED" in r for r in g1.reasons)


# ==============================================================================
# Round 21 Canaries (C91-C93): SSOT Float64/Nullable/Mixed YYYYMMDD Date Guard,
# Sparse/Non-Finite Passport Markdown Renderers, and Deterministic Weights Hash
# ==============================================================================


def test_canary_c91_float64_nullable_mixed_yyyymmdd_and_qdata_pit_ann_date(tmp_path: Path) -> None:
    """C91: float64/nullable/mixed YYYYMMDD dates must NEVER silently parse as 1970-01-01 epoch ns and break PIT guards."""
    from strategy_evaluation._normalize import normalize_date_index, normalize_date_series
    from strategy_evaluation.data.qdata_lake import load_qdata_table
    from strategy_evaluation.filters.risk_gate import _normalize_dt_index

    # 1. float64 YYYYMMDD with NaN
    s_f64 = pd.Series([20240102.0, 20240103.0, np.nan], dtype="float64")
    dt_f64 = normalize_date_series(s_f64, coerce=False)
    assert dt_f64.iloc[0] == pd.Timestamp("2024-01-02")
    assert dt_f64.iloc[1] == pd.Timestamp("2024-01-03")
    assert pd.isna(dt_f64.iloc[2])

    # 2. Nullable Int64 with pd.NA
    s_i64 = pd.Series([20240102, pd.NA], dtype="Int64")
    dt_i64 = normalize_date_series(s_i64, coerce=False)
    assert dt_i64.iloc[0] == pd.Timestamp("2024-01-02")
    assert pd.isna(dt_i64.iloc[1])

    # 3. String float "20240102.0" and mixed int + ISO string
    s_mix = pd.Series(["20240102.0", 20240103, "2024-01-04"], dtype="object")
    dt_mix = normalize_date_series(s_mix, coerce=False)
    assert list(dt_mix) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]

    # 4. Non-8-digit numeric dates must fail closed (raise or NaT), NEVER 1970-01-01
    with pytest.raises(ValueError, match="YYYYMMDD"):
        normalize_date_series(pd.Series([202401, 202402]), coerce=False)
    dt_bad = normalize_date_series(pd.Series([202401, 202402]), coerce=True)
    assert dt_bad.isna().all()

    # 5. normalize_date_index & risk_gate._normalize_dt_index accept float64 YYYYMMDD cleanly
    idx_f64 = pd.Index([20240102.0, 20240103.0], dtype="float64")
    assert list(normalize_date_index(idx_f64)) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert list(_normalize_dt_index(idx_f64, name="dates")) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]

    # 6. End-to-end qdata_lake PIT as_of guard with float64 ann_date containing NaN
    fin_df = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "ann_date": [20240102.0, 20240601.0, np.nan],
            "roe": [0.10, 0.99, 0.50],
        }
    )
    pq_path = tmp_path / "financials.parquet"
    fin_df.to_parquet(pq_path, index=False)
    pit_df = load_qdata_table(tmp_path, "financials", as_of="2024-03-01")
    assert len(pit_df) == 1
    assert float(pit_df["roe"].iloc[0]) == pytest.approx(0.10)


def test_canary_c92_passport_markdown_report_handles_sparse_and_nonfinite_fields() -> None:
    """C92: Passport Markdown renderers must never crash with KeyError/TypeError on sparse or non-finite fields."""
    from strategy_evaluation.passport.report import (
        render_portfolio_passport_md,
        render_strategy_passport_md,
    )
    from strategy_evaluation.passport.schema import PortfolioPassport, StrategyPassport

    sp = StrategyPassport(
        schema_version="0.3.5",
        mode="candidate",
        verdict="REJECT",
        strategy_id="sparse_strat",
        family_id="fam1",
        track="full_a_alpha",
        orthogonality_scope="full_a_alpha",
        logic_sha256="abcdef1234567890",
        bundle_version="v1",
        manifest_commit=None,
        trial_count=1,
        approved_presets=(),
        rejected_presets={"partial": ["FAIL"]},
        preset_results={
            "partial": {"passed": False, "fill_ratio_50w": float("nan"), "excess_cagr_2x": "bad"},
            "corrupt": "not_a_dict",  # type: ignore[dict-item]
        },
        recommended_weight_range=(0.0, 0.0),
        soft_warnings=(),
        reasons=("GATE1_FAIL",),
        issued_at="2026-01-01T00:00:00Z",
        expires_at="2026-04-01T00:00:00Z",
    )
    md_s = render_strategy_passport_md(sp)
    assert "# Strategy Admission Passport: `sparse_strat`" in md_s
    assert "`partial`" in md_s

    pp = PortfolioPassport(
        schema_version="0.3.5",
        verdict="REJECT",
        portfolio_id="sparse_port",
        sleeves=[{"strategy_id": "s1", "weight": None}, "bad_sleeve"],  # type: ignore[list-item]
        netting_policy="full",
        overlay_caps={},
        trial_count=1,
        unnetted_ann_turnover=0.0,
        netted_ann_turnover=0.0,
        netting_savings_ratio=float("nan"),
        fill_ratio_50w=float("inf"),
        fill_ratio_100w=0.95,
        excess_cagr_2x=0.0,
        delta_sharpe_full=0.0,
        delta_mdd_full=0.0,
        delta_sharpe_fpe=0.0,
        soft_warnings=(),
        reasons=("FAIL",),
        issued_at="2026-01-01T00:00:00Z",
        expires_at="2026-04-01T00:00:00Z",
    )
    md_p = render_portfolio_passport_md(pp)
    assert "# Portfolio Admission Passport: `sparse_port`" in md_p
    assert "`s1`" in md_p


def test_canary_c93_compute_weights_sha256_non_numeric_and_order_deterministic() -> None:
    """C93: compute_weights_sha256 must coerce non-numeric weights safely and remain deterministic regardless of row order."""
    from strategy_evaluation.contracts.protocol import compute_weights_sha256

    df1 = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02", "2024-01-03"],
            "symbol": ["000001.SZ", "000001.SZ", "000002.SZ"],
            "weight": [0.2, 0.5, "bad"],
        }
    )
    df2 = df1.iloc[::-1].reset_index(drop=True)
    h1 = compute_weights_sha256(df1)
    h2 = compute_weights_sha256(df2)
    assert len(h1) == 64
    assert h1 == h2


# ==============================================================================
# Round 22 Canaries (C94-C96): SSOT Scalar Timestamp (YYYYMMDD int/float & tz),
# Portfolio Netting Fail-Closed Non-Finite/Negative Weights, and CLI Date Filter
# ==============================================================================


def test_canary_c94_scalar_timestamp_and_qdata_partition_pruning_yyyymmdd_int_float(tmp_path: Path) -> None:
    """C94: normalize_scalar_timestamp & qdata_lake MUST parse int/float YYYYMMDD and tz-aware scalars (never 1970-01-01)."""
    from strategy_evaluation._normalize import normalize_scalar_timestamp
    from strategy_evaluation.data.qdata_lake import _normalize_scalar_ts, _prune_partition_files

    assert normalize_scalar_timestamp(20240102) == pd.Timestamp("2024-01-02")
    assert normalize_scalar_timestamp(20240102.0) == pd.Timestamp("2024-01-02")
    assert normalize_scalar_timestamp("20240102.0") == pd.Timestamp("2024-01-02")
    assert normalize_scalar_timestamp("2024-01-02T15:00:00+08:00") == pd.Timestamp("2024-01-02")
    assert _normalize_scalar_ts(20240301) == pd.Timestamp("2024-03-01")
    with pytest.raises(ValueError, match="Unparseable scalar timestamp"):
        normalize_scalar_timestamp(202401)

    f2023 = tmp_path / "daily_2023.parquet"
    f2024 = tmp_path / "daily_2024.parquet"
    f2025 = tmp_path / "daily_2025.parquet"
    kept = _prune_partition_files([f2023, f2024, f2025], start_date=20240101, as_of=20241231.0)
    assert kept == [f2024]


def test_canary_c95_portfolio_netting_rejects_nonfinite_string_and_negative_sleeve_weights() -> None:
    """C95: combine_sleeve_weights must fail closed on NaN, Inf, string, or negative (short) sleeve weights."""
    from strategy_evaluation.execution.portfolio_netting import (
        PortfolioSleeveInput,
        combine_sleeve_weights,
    )

    for bad_w in (float("inf"), float("nan"), "bad_str", -0.25):
        sl = PortfolioSleeveInput(
            strategy_id="poison_sleeve",
            preset="p1",
            weight=0.5,
            weights_df=pd.DataFrame(
                {
                    "date": ["2024-01-02"],
                    "symbol": ["000001.SZ"],
                    "weight": [bad_w],
                }
            ),
        )
        with pytest.raises(ValueError, match="poison_sleeve"):
            combine_sleeve_weights([sl])


def test_canary_c96_cli_market_data_filter_accepts_tz_aware_and_yyyymmdd_bounds(tmp_path: Path) -> None:
    """C96: CLI _load_market_data_from_args must handle tz-aware & YYYYMMDD start/end bounds without TypeError."""
    import argparse

    from strategy_evaluation.cli import _load_market_data_from_args

    csv_path = tmp_path / "md.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "close": [10.0, 10.5, 11.0],
        }
    ).to_csv(csv_path, index=False)
    args = argparse.Namespace(
        qdata_root=None,
        market_data=str(csv_path),
        start_date="2024-01-03T09:30:00+08:00",
        end_date=20240103,
    )
    out = _load_market_data_from_args(args)
    assert len(out) == 1
    assert float(out["close"].iloc[0]) == pytest.approx(10.5)


# ---------------------------------------------------------------------------
# Round 23: Rebase audit on origin/main@9548225 (C97-C99)
# ---------------------------------------------------------------------------


def test_c97_resolve_qdata_root_whitespace_env_fallback_and_cli_blank_benchmark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """C97: Whitespace-only QDATA_ROOT falls back to QDATA_MARKET_DATA_DIR; blank --benchmark is ignored cleanly."""
    import argparse
    import warnings

    from strategy_evaluation.cli import _load_benchmark_from_args
    from strategy_evaluation.data.qdata_lake import resolve_qdata_root

    fallback_dir = tmp_path / "qdata_fallback"
    monkeypatch.setenv("QDATA_ROOT", "   ")
    monkeypatch.setenv("QDATA_MARKET_DATA_DIR", str(fallback_dir))
    assert resolve_qdata_root() == fallback_dir

    args = argparse.Namespace(qdata_root=str(fallback_dir), market_data=None, benchmark="   ")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ser, code = _load_benchmark_from_args(args)
    assert ser is None
    assert code is None
    assert len(caught) == 0


def test_c98_non_dict_passport_root_and_card_hash_reject_nan(tmp_path: Path) -> None:
    """C98: Non-dict strict JSON passport fails closed without AttributeError; card hash enforces allow_nan=False."""
    import json

    from strategy_evaluation.contracts.card import compute_logic_sha256
    from strategy_evaluation.gates.portfolio_runner import load_fpe_release_as_profile

    pp_dir = tmp_path / "passports"
    pp_dir.mkdir()
    (pp_dir / "s1_passport.json").write_text("[]", encoding="utf-8")
    rel = tmp_path / "release.json"
    rel.write_text(
        json.dumps(
            {
                "decision_level": "STRATEGY_BUDGET",
                "allocations": [{"strategy_id": "s1", "allocation": 1.0, "selected": True}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be an object"):
        load_fpe_release_as_profile(rel, passports_dir=pp_dir)

    card = _make_card("c98_nan_card")
    card.presets[0].params["bad"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float"):
        compute_logic_sha256(None, card)


def test_c99_normalize_date_series_mixed_tz_preserves_local_date_zero_warnings() -> None:
    """C99: Mixed timezone ISO strings preserve local calendar dates with zero FutureWarning and ns unit."""
    import warnings

    from strategy_evaluation._normalize import normalize_date_series

    raw = pd.Series(
        [
            "2024-01-02T00:00:00+08:00",
            "2024-01-03T00:00:00+00:00",
            "2024-01-04T00:00:00+08:00",
            "2024-01-05T00:00:00-05:00",
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = normalize_date_series(raw, coerce=True)
    assert len(caught) == 0, [str(w.message) for w in caught]
    assert out.dtype == "datetime64[ns]"
    assert out.tolist() == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
    ]


def test_c100_passport_verify_rejects_missing_identity_and_contradictory_presets(tmp_path: Path) -> None:
    """C100: verify_strategy_passport & verify_portfolio_passport fail-closed on missing identity/issued_at or contradictory presets."""
    from strategy_evaluation.contracts.protocol import compute_weights_sha256
    from strategy_evaluation.passport.schema import (
        PORTFOLIO_PASSPORT_SCHEMA,
        STRATEGY_PASSPORT_SCHEMA,
        compute_passport_sha256,
        verify_portfolio_passport,
        verify_strategy_passport,
    )

    w_df = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.5]})
    w_path = tmp_path / "w.parquet"
    w_df.to_parquet(w_path, index=False)
    w_sha = compute_weights_sha256(w_df)

    # 1. Missing required identity & issued_at fields (even if re-signed with valid sha256)
    minimal_sp = {
        "schema_version": STRATEGY_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "mode": "entrypoint",
        "approved_presets": ["50w"],
        "preset_results": {"50w": {"passed": True, "weights_path": "w.parquet", "weights_sha256": w_sha}},
        "expires_at": "2099-01-01T00:00:00+00:00",
    }
    minimal_sp["passport_sha256"] = compute_passport_sha256(minimal_sp)
    sp_min_file = tmp_path / "min_passport.json"
    sp_min_file.write_text(json.dumps(minimal_sp), encoding="utf-8")
    res_min = verify_strategy_passport(sp_min_file)
    assert not res_min.valid
    assert any("PASSPORT_MISSING_FIELD" in e for e in res_min.errors)

    # 2. Duplicate approved_presets, overlap with rejected_presets, and preset_results[k].preset mismatch
    bad_presets_sp = {
        "schema_version": STRATEGY_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "mode": "entrypoint",
        "strategy_id": "s_bad",
        "family_id": "fam_bad",
        "track": "low_freq",
        "logic_sha256": "a" * 64,
        "issued_at": "2026-01-01T00:00:00+00:00",
        "expires_at": "2099-01-01T00:00:00+00:00",
        "approved_presets": ["50w", "50w"],
        "rejected_presets": {"50w": ["FAIL"]},
        "preset_results": {
            "50w": {"preset": "100w", "passed": True, "weights_path": "w.parquet", "weights_sha256": w_sha}
        },
    }
    bad_presets_sp["passport_sha256"] = compute_passport_sha256(bad_presets_sp)
    sp_bad_file = tmp_path / "bad_presets_passport.json"
    sp_bad_file.write_text(json.dumps(bad_presets_sp), encoding="utf-8")
    res_bad = verify_strategy_passport(sp_bad_file)
    assert not res_bad.valid
    assert any("duplicate approved preset" in e for e in res_bad.errors)
    assert any("both approved_presets and rejected_presets" in e for e in res_bad.errors)
    assert any("mismatch" in e for e in res_bad.errors)

    # 3. Portfolio passport missing portfolio_id and issued_at
    minimal_pp = {
        "schema_version": PORTFOLIO_PASSPORT_SCHEMA,
        "verdict": "PASS",
        "sleeves": [{"strategy_id": "s1", "preset": "50w", "weight": 0.5}],
        "netting_policy": "weighted_sum",
        "expires_at": "2099-01-01T00:00:00+00:00",
    }
    minimal_pp["passport_sha256"] = compute_passport_sha256(minimal_pp)
    pp_min_file = tmp_path / "port_min_passport.json"
    pp_min_file.write_text(json.dumps(minimal_pp), encoding="utf-8")
    res_pp = verify_portfolio_passport(pp_min_file)
    assert not res_pp.valid
    assert any("portfolio_id" in e for e in res_pp.errors)
    assert any("issued_at" in e for e in res_pp.errors)


def test_c101_export_fpe_rejects_non_dict_passport_root_under_fail_on_invalid(tmp_path: Path) -> None:
    """C101: export_passports_for_fpe must fail-closed on non-dict JSON root when fail_on_invalid=True."""
    from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe

    pp_dir = tmp_path / "passports"
    pp_dir.mkdir()
    (pp_dir / "corrupt_passport.json").write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError, match="must be an object"):
        export_passports_for_fpe(
            passports_dir=pp_dir,
            output_dir=tmp_path / "fpe_out",
            fail_on_invalid=True,
        )


def test_c102_risk_gate_live_incremental_matches_batch_across_halts_and_thin_cs() -> None:
    """C102: RiskGateFilter v9 single-day incremental stepping via hysteresis_state is bit-for-bit identical to batch backtest across market-wide halts and thin cross-sections."""
    from strategy_evaluation.contracts.factor_manifest import AdmittedFactorEntry, FactorManifest
    from strategy_evaluation.filters.risk_gate import RiskGateConfig, RiskGateFilter

    manifest = FactorManifest(
        schema_version="factor_manifest/1.0",
        factor_compute_commit="a" * 40,
        factor_evaluation_commit="b" * 40,
        generated_at="2026-01-01T00:00:00+00:00",
        manifest_sha256="c" * 64,
        factors={"f1": AdmittedFactorEntry(factor_id="f1", route="GATE_ONLY", direction=1, best_horizon=5)},
    )
    rg = RiskGateFilter(manifest, RiskGateConfig.neut6_drop20_buf5())
    dates = pd.bdate_range("2024-01-02", periods=6)
    syms = [f"{i:06d}.SZ" for i in range(1, 201)]
    rng = np.random.default_rng(42)
    f1 = pd.DataFrame(rng.normal(size=(6, 200)), index=dates, columns=syms)
    lmv = pd.DataFrame(rng.uniform(20, 25, size=(6, 200)), index=dates, columns=syms)
    ind = pd.DataFrame({s: [f"Ind{int(s[:6]) % 5}"] * 6 for s in syms}, index=dates)
    elig = pd.DataFrame(True, index=dates, columns=syms)

    # Test both market-wide suspension (0 eligible) and thin cross-section (< min_cross_section) on day 2
    elig_halt = elig.copy()
    elig_halt.iloc[2, :] = False
    f1_thin = f1.copy()
    f1_thin.iloc[2, 3:] = np.nan

    for e_df, f_df in [(elig_halt, f1), (elig, f1_thin)]:
        batch = rg.compute_keep_mask({"f1": f_df}, eligible=e_df, log_mktcap=lmv, industry=ind)
        state = None
        for t in range(len(dates)):
            sl = slice(t, t + 1)
            step = rg.compute_keep_mask(
                {"f1": f_df.iloc[sl]},
                eligible=e_df.iloc[sl],
                log_mktcap=lmv.iloc[sl],
                industry=ind.iloc[sl],
                initial_held=state,
            )
            state = step.hysteresis_state
            pd.testing.assert_series_equal(step.keep_mask.iloc[0], batch.keep_mask.iloc[t])
        assert state is not None
        assert batch.hysteresis_state is not None
        pd.testing.assert_series_equal(state, batch.hysteresis_state)


def test_c103_gate3_short_window_single_day_windfall_masking_slow_bleed() -> None:
    """C103: Gate 3 must reject a 50-day strategy whose positive return comes solely from a single-day windfall masking steady bleed."""
    from strategy_evaluation.execution.replay import ReplayResult
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3

    dates = pd.bdate_range("2024-01-02", periods=50)
    ex = pd.Series([-0.002] * 50, index=dates, dtype=float)
    ex.iloc[10] = 0.25  # 1-day +25% windfall masking 49 days of -0.2%/day bleed
    bench = pd.Series(0.0, index=dates, dtype=float)
    dummy_replay = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=bench,
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=1.0,
        cagr_1x=0.50,
        excess_cagr_1x=0.50,
        excess_cagr_2x=0.45,
        sharpe_1x=2.0,
        max_drawdown_1x=0.10,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g3 = run_gate3(replay=dummy_replay, pit_factors_5f=None, n_trials=1)
    assert not g3.passed
    assert any("OUTLIER_JACKPOT_DEPENDENCE" in r for r in g3.reasons)


def test_c104_qdata_snapshot_strict_json_and_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C104: qdata v2 publication() must enforce RFC 8259 strict JSON, reject non-object roots, and block '.'/'..'/'\x00' snapshot IDs."""
    pytest.importorskip("qdata", minversion="2.0")
    from strategy_evaluation.data._qdata_snapshot import publication

    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()

    # 1) Path traversal / dot-segment / null-byte snapshot IDs must raise ValueError cleanly
    for bad_sid in (".", "..", "a\x00b", "../escape"):
        (snap_dir / "CURRENT").write_text(bad_sid, encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid qdata snapshot id"):
            publication(tmp_path)

    # 2) Valid COMMITTED manifest containing NaN violates RFC 8259 and must be rejected
    (snap_dir / "CURRENT").write_text("snap_nan", encoding="utf-8")
    (snap_dir / "snap_nan.json").write_text(
        '{"snapshot_id": "snap_nan", "status": "COMMITTED", "partitions": [{"rows": NaN}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Non-(?:finite|standard) JSON constant"):
        publication(tmp_path)

    # 3) Non-dict JSON root must raise ValueError cleanly (never AttributeError)
    (snap_dir / "CURRENT").write_text("snap_list", encoding="utf-8")
    (snap_dir / "snap_list.json").write_text('[1, 2, 3]', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid qdata publication"):
        publication(tmp_path)


def test_c105_qdata_market_panel_forwards_end_date_to_basic_and_zero_vol_vwap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C105: load_qdata_market_panel must forward end_date to basic_table (for qdata v2 PIT cutoffs) and compute vwap without RuntimeWarning on zero-volume bars."""
    import strategy_evaluation.data.qdata_lake as ql

    daily_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    daily_dir.mkdir(parents=True)
    meta_dir = tmp_path / "market_data" / "meta" / "stock_basic"
    meta_dir.mkdir(parents=True)

    dates = pd.bdate_range("2024-01-02", periods=5)
    pd.DataFrame(
        {
            "date": dates,
            "symbol": ["000001.SZ"] * 5,
            "open": [10.0] * 5,
            "high": [10.5] * 5,
            "low": [9.5] * 5,
            "close": [10.0] * 5,
            "amount": [100000.0, 0.0, 100000.0, 0.0, 100000.0],
            "volume": [10000.0, 0.0, 10000.0, 0.0, 10000.0],
            "adjust": ["none"] * 5,
        }
    ).to_parquet(daily_dir / "2024.parquet")
    pd.DataFrame({"symbol": ["000001.SZ"], "industry": ["Bank"]}).to_parquet(meta_dir / "basic.parquet")

    seen_basic_end_dates: list[str | None] = []
    orig_load = ql.load_qdata_table

    def spy_load(qdata_root, table_name, **kwargs):
        if table_name == "stock_basic":
            seen_basic_end_dates.append(kwargs.get("end_date"))
        return orig_load(qdata_root, table_name, **kwargs)

    monkeypatch.setattr(ql, "load_qdata_table", spy_load)
    panel = ql.load_qdata_market_panel(
        tmp_path,
        basic_table="stock_basic",
        adj_table=None,
        end_date="2024-01-08",
    )
    assert seen_basic_end_dates == ["2024-01-08"]
    assert panel["industry"].tolist() == ["Bank"] * len(panel)
    assert panel["vwap"].notna().all()


def test_c106_strategy_card_rejects_float_ints_and_nan_params_without_crash(tmp_path: Path) -> None:
    """C106: load_strategy_card + validate() must reject non-integer hold_days/tranche_divisor and NaN preset params cleanly without crashing evaluate_strategy."""
    from strategy_evaluation.contracts.card import load_strategy_card
    from strategy_evaluation.gates.runner import evaluate_strategy

    bad_card = load_strategy_card(
        {
            "strategy_id": "c106_bad_card",
            "track": "low_freq",
            "rebalance_type": "event",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["stock_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "hold_days": 1.5,
            "presets": [{"name": "p1", "tranche_divisor": 2.5, "params": {"k": float("nan")}}],
        }
    )
    errs = bad_card.validate()
    assert any("hold_days" in e for e in errs)
    assert any("tranche_divisor" in e for e in errs)
    assert any("non-finite" in e for e in errs)

    # evaluate_strategy must emit a clean REJECT passport (never crash in compute_logic_sha256)
    dummy_md = pd.DataFrame(
        {"date": pd.bdate_range("2024-01-02", periods=3), "symbol": ["000001.SZ"] * 3, "close": [10.0] * 3}
    )
    pp = evaluate_strategy(
        card=bad_card,
        market_data=dummy_md,
        mode="signals",
        signals_df=pd.DataFrame(columns=["date", "symbol", "weight"]),
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert (tmp_path / "out" / "c106_bad_card_passport.json").exists()


def test_c107_factor_manifest_rejects_bool_and_float_optional_numeric_fields() -> None:
    """C107: load_factor_manifest must fail closed on boolean icir/q_value/eval_window_days or non-integer float eval_window_days."""
    from strategy_evaluation.contracts.factor_manifest import load_factor_manifest

    base_entry = {"route": "MAIN_POOL", "direction": 1, "best_horizon": 5, "gate6_pass": True}
    for bad_field, bad_val in (
        ("icir", True),
        ("q_value", False),
        ("gate7_retention", True),
        ("eval_window_days", True),
        ("eval_window_days", 12.5),
    ):
        with pytest.raises(ValueError):
            load_factor_manifest(
                {
                    "schema_version": "factor_manifest/1.0",
                    "factors": {"f1": {**base_entry, bad_field: bad_val}},
                }
            )


def test_c108_gate1_catches_1day_and_3day_lookahead_and_asof_sniffer() -> None:
    """C108: Gate 1 causality must catch 1-date lookahead and 3-date as_of-sniffing future-suffix cheaters."""
    from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
    from strategy_evaluation.contracts.protocol import StrategyContext
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    dates = pd.bdate_range("2024-01-02", periods=60)
    md = pd.DataFrame(
        [
            {
                "date": d,
                "symbol": s,
                "open": 10.0 + 0.1 * idx,
                "close": 10.0 + 0.1 * idx,
                "high": 10.5 + 0.1 * idx,
                "low": 9.5 + 0.1 * idx,
                "amount": 1e7,
                "volume": 1e6,
            }
            for idx, d in enumerate(dates)
            for s in ("000001.SZ", "000002.SZ")
        ]
    )
    card = StrategyCard(
        strategy_id="c108_1day_la",
        family_id="c108",
        track="mid_freq",
        rebalance_type="event",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("daily_ohlcv",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec(name="default", params={}),),
    )

    # 1-date lookahead cheater
    def evil_1day(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data
        last_close = float(df.sort_values("date")["close"].iloc[-1])
        first_date = df["date"].min()
        w = 0.5 if last_close > 12.0 else 0.1
        return pd.DataFrame({"date": [first_date], "symbol": ["000001.SZ"], "weight": [w]})

    w1 = evil_1day(StrategyContext(market_data=md, as_of=None, preset_params={}, card=card))
    res1 = run_gate1(card=card, preset=card.presets[0], weights_df=w1, market_data=md, mode="entrypoint", builder=evil_1day)
    assert not res1.passed
    assert any("LOOKAHEAD" in r for r in res1.reasons)

    # 3-date as_of-sniffer cheater (only peeks when as_of is None, emits 3 dates)
    def evil_3day_sniffer(ctx: StrategyContext) -> pd.DataFrame:
        df = ctx.market_data.sort_values("date")
        uniq = sorted(df["date"].unique())
        pick = uniq[:3]
        if ctx.as_of is None and len(uniq) > 5:
            future_mean = float(df[df["date"] == uniq[-1]]["close"].mean())
            w = 0.55 if future_mean > 15.8 else 0.25
        else:
            w = 0.55
        return pd.DataFrame({"date": pick, "symbol": ["000001.SZ"] * len(pick), "weight": [w] * len(pick)})

    w3 = evil_3day_sniffer(StrategyContext(market_data=md, as_of=None, preset_params={}, card=card))
    res3 = run_gate1(
        card=card, preset=card.presets[0], weights_df=w3, market_data=md, mode="entrypoint", builder=evil_3day_sniffer
    )
    assert not res3.passed
    assert any("LOOKAHEAD_FUTURE_PERTURBATION" in r for r in res3.reasons)


def test_c109_fpe_export_rejects_returns_path_traversal_and_invalid_max_weight(tmp_path: Path) -> None:
    """C109: export_passports_for_fpe must fail closed on returns_path traversal and invalid max_portfolio_weight."""
    from datetime import datetime, timedelta, timezone

    from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
    from strategy_evaluation.passport.schema import compute_passport_sha256

    now = datetime.now(timezone.utc)
    base_pp = {
        "schema_version": "strategy_passport/1.0",
        "verdict": "PASS",
        "mode": "entrypoint",
        "strategy_id": "s_trav",
        "family_id": "fam",
        "track": "low_freq",
        "logic_sha256": "a" * 64,
        "approved_presets": ["p1"],
        "rejected_presets": {},
        "preset_results": {
            "p1": {
                "preset": "p1",
                "passed": True,
                "weights_path": "s_trav_p1_weights.parquet",
                "weights_sha256": "b" * 64,
                "returns_path": "../../etc/passwd",
            }
        },
        "max_portfolio_weight": 0.25,
        "qualified_functions": "RETURN",
        "issued_at": now.isoformat(),
        "expires_at": (now + timedelta(days=30)).isoformat(),
    }
    base_pp["passport_sha256"] = compute_passport_sha256(base_pp)
    pp_dir = tmp_path / "passports"
    pp_dir.mkdir()
    (pp_dir / "s_trav_passport.json").write_text(json.dumps(base_pp, allow_nan=False), encoding="utf-8")

    # Even with verify_weights=False, returns_path traversal must fail closed
    with pytest.raises(ValueError, match="returns_path|Invalid returns artifact|No valid PASS"):
        export_passports_for_fpe(
            passports_dir=pp_dir,
            output_dir=tmp_path / "out1",
            verify_weights=False,
            fail_on_invalid=True,
        )

    # Boolean max_portfolio_weight must also fail closed
    bad_w_pp = dict(base_pp)
    bad_w_pp["strategy_id"] = "s_boolw"
    bad_w_pp["max_portfolio_weight"] = True
    bad_w_pp["preset_results"] = {
        "p1": {
            "preset": "p1",
            "passed": True,
            "weights_path": "s_boolw_p1_weights.parquet",
            "weights_sha256": "b" * 64,
        }
    }
    bad_w_pp["passport_sha256"] = compute_passport_sha256(bad_w_pp)
    pp_dir2 = tmp_path / "passports2"
    pp_dir2.mkdir()
    (pp_dir2 / "s_boolw_passport.json").write_text(json.dumps(bad_w_pp, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="max_portfolio_weight"):
        export_passports_for_fpe(
            passports_dir=pp_dir2,
            output_dir=tmp_path / "out2",
            verify_weights=False,
            fail_on_invalid=True,
        )


def test_c110_load_fpe_release_rejects_non_list_allocations_and_approved_presets(tmp_path: Path) -> None:
    """C110: load_fpe_release_as_profile must reject non-list allocations and non-list approved_presets."""
    from strategy_evaluation.gates.portfolio_runner import load_fpe_release_as_profile

    rel = tmp_path / "release.json"
    for bad_allocs in ("bad", 123, {"s1": 0.5}):
        rel.write_text(json.dumps({"decision_level": "STRATEGY_BUDGET", "allocations": bad_allocs}), encoding="utf-8")
        with pytest.raises(ValueError, match="allocations"):
            load_fpe_release_as_profile(rel, passports_dir=tmp_path)

    # Non-list approved_presets in referenced passport
    rel.write_text(
        json.dumps(
            {
                "decision_level": "STRATEGY_BUDGET",
                "allocations": [{"strategy_id": "s1", "allocation": 0.5, "selected": True}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "s1_passport.json").write_text(
        json.dumps({"approved_presets": "preset_a"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="approved_presets"):
        load_fpe_release_as_profile(rel, passports_dir=tmp_path)


def test_c111_verify_strategy_passport_handles_unhashable_approved_presets(tmp_path: Path) -> None:
    """C111: verify_strategy_passport must return valid=False (not TypeError) on unhashable approved_presets entries."""
    from strategy_evaluation.passport.schema import verify_strategy_passport

    p = tmp_path / "evil_passport.json"
    p.write_text(
        json.dumps({"schema_version": "strategy_passport/1.0", "verdict": "PASS", "approved_presets": [{"a": 1}]}),
        encoding="utf-8",
    )
    res = verify_strategy_passport(p, verify_weights=True)
    assert not res.valid
    assert any("approved_presets" in e for e in res.errors)


def test_c112_data_modules_import_without_circular_dependency() -> None:
    """C112: strategy_evaluation.data.qdata_lake and _qdata_snapshot must import cleanly in isolation."""
    import os
    import subprocess
    import sys

    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for mod in (
        "strategy_evaluation.data",
        "strategy_evaluation.data._qdata_snapshot",
        "strategy_evaluation.data.qdata_lake",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod}"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Circular/import error for {mod}: {proc.stderr}"


def test_c113_verify_portfolio_passport_rejects_duplicate_sleeves(tmp_path: Path) -> None:
    """C113: verify_portfolio_passport must fail closed on duplicate (strategy_id, preset) sleeves."""
    from datetime import datetime, timedelta, timezone

    from strategy_evaluation.passport.schema import (
        compute_passport_sha256,
        verify_portfolio_passport,
    )

    now = datetime.now(timezone.utc)
    pp = {
        "schema_version": "portfolio_passport/1.0",
        "verdict": "PASS",
        "portfolio_id": "c113_dup_sleeves",
        "sleeves": [
            {"strategy_id": "s1", "preset": "p1", "weight": 0.4},
            {"strategy_id": "s1", "preset": "p1", "weight": 0.4},
        ],
        "netting_policy": "weighted_sum",
        "overlay_caps": {"max_single_stock_weight": 0.06, "max_industry_weight": 0.20},
        "issued_at": now.isoformat(),
        "expires_at": (now + timedelta(days=30)).isoformat(),
    }
    pp["passport_sha256"] = compute_passport_sha256(pp)
    p = tmp_path / "port_dup.json"
    p.write_text(json.dumps(pp, allow_nan=False), encoding="utf-8")
    res = verify_portfolio_passport(p)
    assert not res.valid
    assert any("duplicate sleeve" in e for e in res.errors)


def test_c114_cli_rejects_inverted_start_end_date_range(tmp_path: Path) -> None:
    """C114: CLI market-data loader must fail fast when --start-date > --end-date."""
    import argparse

    from strategy_evaluation.cli import _load_market_data_from_args

    mp = tmp_path / "md.parquet"
    pd.DataFrame(
        {"date": pd.bdate_range("2024-01-02", periods=3), "symbol": ["000001.SZ"] * 3, "close": [10.0] * 3}
    ).to_parquet(mp, index=False)
    args = argparse.Namespace(
        market_data=str(mp),
        start_date="2024-12-31",
        end_date="2024-01-01",
        qdata_root=None,
    )
    with pytest.raises(ValueError, match="start-date"):
        _load_market_data_from_args(args)
