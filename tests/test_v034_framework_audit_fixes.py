"""Comprehensive regression tests for v0.3.4 full-codebase framework & logic audit fixes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
from strategy_evaluation.bundle.reference import ReferenceBundle, load_reference_bundle
from strategy_evaluation.cli import main as cli_main
from strategy_evaluation.contracts.card import (
    FactorDependency,
    PresetSpec,
    StrategyCard,
    compute_logic_sha256,
    load_strategy_card,
)
from strategy_evaluation.contracts.factor_manifest import (
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_evaluation.contracts.protocol import validate_target_weights_frame
from strategy_evaluation.data.qdata_lake import (
    load_qdata_benchmark_returns,
    load_qdata_market_panel,
)
from strategy_evaluation.execution.portfolio_netting import (
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    ReplayResult,
    _apply_a_share_execution_locks,
    prepare_market_panel,
    run_strategy_replay,
)
from strategy_evaluation.execution.sizing import apply_weight_caps
from strategy_evaluation.gates.gate1_contract_causality import run_gate1
from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
from strategy_evaluation.gates.gate4_orthogonality import run_gate4
from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio
from strategy_evaluation.gates.runner import evaluate_strategy
from strategy_evaluation.ledger.trial_ledger import TrialLedger
from strategy_evaluation.passport.schema import (
    verify_portfolio_passport,
    verify_strategy_passport,
)


def _make_card(**overrides) -> StrategyCard:
    base = dict(
        strategy_id="test_strat",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("daily",),
        max_portfolio_weight=0.25,
        max_single_stock_weight=0.06,
        max_industry_weight=0.20,
        signal_origin="non_factor",
        presets=(PresetSpec(name="default", tranche_divisor=1),),
        hold_days=20,
        benchmark="CSI300",
    )
    base.update(overrides)
    return StrategyCard(**base)


def test_logic_sha256_covers_hold_days_benchmark_and_fpe_fields() -> None:
    c1 = _make_card(hold_days=20, benchmark="CSI300", qualified_functions=("RETURN",))
    c2 = _make_card(hold_days=5, benchmark="CSI300", qualified_functions=("RETURN",))
    c3 = _make_card(hold_days=20, benchmark="CSI500", qualified_functions=("RETURN",))
    c4 = _make_card(hold_days=20, benchmark="CSI300", qualified_functions=("PROTECTION",))
    assert compute_logic_sha256(None, c1) != compute_logic_sha256(None, c2)
    assert compute_logic_sha256(None, c1) != compute_logic_sha256(None, c3)
    assert compute_logic_sha256(None, c1) != compute_logic_sha256(None, c4)

    bad = _make_card(hold_days=0, max_gross_capacity_cny=float("nan"))
    errs = bad.validate()
    assert any("hold_days" in e for e in errs)
    assert any("max_gross_capacity_cny" in e for e in errs)


def test_manifest_supports_conditional_regime_and_rejects_nan_float() -> None:
    mf = load_factor_manifest(
        {
            "schema_version": "factor_manifest/1.1",
            "factor_compute_commit": "abc1111",
            "factor_evaluation_commit": "def1111",
            "generated_at": "2026-12-22T00:00:00Z",
            "factors": {
                "f_cond": {
                    "route": "CONDITIONAL_REGIME",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                    "valid_regime": "LOW_VOL",
                    "target_regimes": ["LOW_VOL"],
                }
            },
        },
        require_sha256=False,
    )
    card = _make_card(
        signal_origin="factor",
        factor_deps=(FactorDependency(factor_id="f_cond", usage="primary"),),
    )
    res = validate_card_against_manifest(card, mf)
    assert res.passed

    with pytest.raises(ValueError, match="finite"):
        load_factor_manifest(
            {
                "schema_version": "factor_manifest/1.1",
                "factors": {
                    "f_bad": {
                        "route": "MAIN_POOL",
                        "direction": 1,
                        "best_horizon": 5,
                        "gate6_pass": True,
                        "icir": float("nan"),
                    }
                },
            }
        )


def test_protocol_rejects_nat_dates_and_null_symbols() -> None:
    df = pd.DataFrame(
        {"date": ["2025-01-02", "not-a-date"], "symbol": ["000001.SZ", None], "weight": [0.5, 0.5]}
    )
    _, errs = validate_target_weights_frame(df)
    assert any("NaT" in e for e in errs)
    assert any("null/empty" in e for e in errs)


def test_qdata_chinext_pre2020_10pct_st_5pct_adj_collision_and_bench_day0(tmp_path: Path) -> None:
    sd_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    af_dir = tmp_path / "market_data" / "daily" / "adj_factor"
    idx_dir = tmp_path / "market_data" / "daily" / "index_daily"
    for d in (sd_dir, af_dir, idx_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "symbol": "300001.SZ",
            "date": "2020-08-20",
            "open": 11.0,
            "high": 11.0,
            "low": 11.0,
            "close": 11.0,
            "pre_close": 10.0,
            "volume": 1000.0,
            "amount": 1100.0,
            "adj_factor": 1.0,
            "is_st": False,
        },
        {
            "symbol": "300001.SZ",
            "date": "2020-08-25",
            "open": 11.0,
            "high": 11.0,
            "low": 11.0,
            "close": 11.0,
            "pre_close": 10.0,
            "volume": 1000.0,
            "amount": 1100.0,
            "adj_factor": 1.0,
            "is_st": False,
        },
        {
            "symbol": "000002.SZ",
            "date": "2020-08-25",
            "open": 10.5,
            "high": 10.5,
            "low": 10.5,
            "close": 10.5,
            "pre_close": 10.0,
            "volume": 1000.0,
            "amount": 1050.0,
            "adj_factor": 1.0,
            "is_st": True,
        },
    ]
    pd.DataFrame(rows).to_parquet(sd_dir / "2020.parquet", index=False)
    af_rows = [{"symbol": r["symbol"], "date": r["date"], "adj_factor": 2.0} for r in rows]
    pd.DataFrame(af_rows).to_parquet(af_dir / "2020.parquet", index=False)
    panel = load_qdata_market_panel(tmp_path, basic_table=None)
    p_pre = panel[
        (panel["symbol"] == "300001.SZ") & (panel["date"] == pd.Timestamp("2020-08-20"))
    ].iloc[0]
    p_post = panel[
        (panel["symbol"] == "300001.SZ") & (panel["date"] == pd.Timestamp("2020-08-25"))
    ].iloc[0]
    p_st = panel[
        (panel["symbol"] == "000002.SZ") & (panel["date"] == pd.Timestamp("2020-08-25"))
    ].iloc[0]
    assert bool(p_pre["is_limit_up"]) is True
    assert bool(p_post["is_limit_up"]) is False
    assert bool(p_st["is_limit_up"]) is True
    assert p_pre["close"] == pytest.approx(22.0)

    pd.DataFrame(
        [
            {"symbol": "000300.SH", "date": "2025-01-02", "close": 4040.0, "pre_close": 4000.0},
            {"symbol": "000300.SH", "date": "2025-01-03", "close": 4080.4, "pre_close": 4040.0},
        ]
    ).to_parquet(idx_dir / "2025.parquet", index=False)
    bench = load_qdata_benchmark_returns(tmp_path, "CSI300", start_date="2025-01-02")
    assert bench.iloc[0] == pytest.approx(0.01, rel=1e-6)
    assert bench.iloc[1] == pytest.approx(0.01, rel=1e-6)


def test_unknown_industry_unified_across_sizing_and_netting() -> None:
    tw = {f"0000{i:02d}.SZ": 0.05 for i in range(1, 11)}
    ind = {sym: "UNKNOWN" for sym in tw}
    capped = apply_weight_caps(tw, ind, max_single_stock_weight=0.06, max_industry_weight=0.20)
    assert sum(capped.values()) == pytest.approx(0.50)

    w_df = pd.DataFrame(
        [{"date": "2025-01-02", "symbol": f"sz.0000{i:02d}", "weight": 0.05} for i in range(1, 11)]
    )
    netted = combine_sleeve_weights(
        [PortfolioSleeveInput("s1", "p1", 1.0, w_df)],
        overlay=PortfolioOverlay(max_single_stock_weight=0.06, max_industry_weight=0.20),
        industries={f"0000{i:02d}.SZ": "UNKNOWN" for i in range(1, 11)},
    )
    assert netted.max_gross_exposure_observed == pytest.approx(0.50)
    assert netted.combined_weights["symbol"].str.endswith(".SZ").all()

    with pytest.raises(ValueError, match="overlap_policy"):
        combine_sleeve_weights(
            [PortfolioSleeveInput("s1", "p1", 1.0, w_df)],
            overlay=PortfolioOverlay(overlap_policy="bad_policy"),
        )


def test_execution_locks_do_not_scale_immovable_suspended_holdings() -> None:
    dates = pd.bdate_range("2025-01-02", periods=2)
    desired = pd.DataFrame(
        [[0.50, 0.30, 0.20], [0.00, 0.30, 0.70]],
        index=dates,
        columns=["A", "B", "C"],
    )
    susp = pd.DataFrame(
        [[False, False, False], [True, True, False]],
        index=dates,
        columns=["A", "B", "C"],
    )
    actual, _, locked_sells, _, _ = _apply_a_share_execution_locks(desired, susp, None, None)
    assert locked_sells == 1
    assert actual.iloc[1]["A"] == pytest.approx(0.50)
    assert actual.iloc[1]["B"] == pytest.approx(0.30)
    assert actual.iloc[1]["C"] == pytest.approx(0.20)


def test_prepare_market_panel_canonicalizes_symbols_and_tz() -> None:
    dates = pd.bdate_range("2025-01-02", periods=5, tz="UTC")
    md = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["sz.000001"] * 5,
            "open": [10.0, 10.1, 10.2, 10.3, 10.4],
            "close": [10.0, 10.1, 10.2, 10.3, 10.4],
        }
    )
    panel = prepare_market_panel(md)
    assert "000001.SZ" in panel.close_mat.columns
    assert panel.close_mat.index.tz is None


def test_gate1_causality_runs_on_short_rebalance_list_and_blocks_future_dates() -> None:
    dates = pd.bdate_range("2025-01-02", periods=20)
    md = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["000001.SZ"] * 20,
            "close": np.linspace(10.0, 12.0, 20),
        }
    )
    card = _make_card(max_single_stock_weight=1.0)
    preset = card.presets[0]

    def leaky_builder(ctx):
        return pd.DataFrame(
            {
                "date": [dates[2], dates[6], dates[10], dates[14]],
                "symbol": ["000001.SZ"] * 4,
                "weight": [0.5] * 4,
            }
        )

    full_w = leaky_builder(None)
    g1 = run_gate1(
        card=card,
        preset=preset,
        weights_df=full_w,
        market_data=md,
        mode="entrypoint",
        builder=leaky_builder,
    )
    assert not g1.passed
    assert any("LOOKAHEAD_FUTURE_DATES" in r for r in g1.reasons)


def test_gate3_calendar_year_boundary_loophole_closed() -> None:
    dates = pd.bdate_range("2024-12-20", "2026-01-10")
    rng = np.random.default_rng(7)
    ex = pd.Series(0.001 + rng.normal(0.0, 0.005, len(dates)), index=dates)
    rep = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=1.0,
        cagr_1x=0.20,
        excess_cagr_1x=0.20,
        excess_cagr_2x=0.18,
        sharpe_1x=2.0,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=None, n_trials=1)
    assert g3.n_calendar_years == 3
    assert any("SHORT_HISTORY_WINDOW" in w for w in g3.soft_warnings)


def test_gate4_handles_empty_bundle_and_partial_engine_history_without_warnings(
    tmp_path: Path,
) -> None:
    dates = pd.bdate_range("2025-01-02", periods=60)
    rng = np.random.default_rng(1)
    cand = pd.Series(rng.normal(0.001, 0.01, len(dates)), index=dates)
    rep = ReplayResult(
        daily_returns_1x=cand,
        daily_returns_2x=cand,
        daily_returns_next_open=cand,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=cand,
        excess_returns_2x=cand,
        ann_turnover_1way=1.0,
        cagr_1x=0.20,
        excess_cagr_1x=0.20,
        excess_cagr_2x=0.18,
        sharpe_1x=1.5,
        max_drawdown_1x=0.05,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    empty_bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=pd.DataFrame(index=dates),
        pit_factors_5f=pd.DataFrame(index=dates),
        production_feeds_catalog=frozenset(),
        bundle_meta={"bundle_version": "empty"},
        age_days=0,
        is_stale=False,
    )
    g4_empty = run_gate4(replay=rep, reference_bundle=empty_bundle, ortho_scope="incremental")
    assert not g4_empty.passed
    assert any("ORTHO_EMPTY_LIVE_BUNDLE" in r for r in g4_empty.reasons)

    e1 = pd.Series(rng.normal(0.0005, 0.01, len(dates)), index=dates)
    e2 = pd.Series([np.nan] * 55 + list(rng.normal(0.0, 0.01, 5)), index=dates)
    partial_bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=pd.DataFrame({"e1": e1, "e2": e2}, index=dates),
        pit_factors_5f=pd.DataFrame(index=dates),
        production_feeds_catalog=frozenset(),
        bundle_meta={"bundle_version": "partial"},
        age_days=0,
        is_stale=False,
    )
    g4_partial = run_gate4(replay=rep, reference_bundle=partial_bundle, ortho_scope="incremental")
    assert g4_partial.passed


def test_passport_verifies_returns_sha256_and_requires_valid_expires_at(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-02", periods=60)
    syms = [f"0000{i:02d}.SZ" for i in range(1, 21)]
    rng = np.random.default_rng(42)
    rows = []
    for sym in syms:
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.002, 0.008, len(dates)))
        for d, c in zip(dates, px):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": c,
                    "close": c,
                    "vwap": c,
                    "raw_close": c,
                    "industry": f"I{int(sym[:6]) % 5}",
                }
            )
    md = pd.DataFrame(rows)

    def builder(ctx):
        avail = sorted(pd.to_datetime(ctx.market_data["date"]).unique())
        out = []
        for d in avail[::20]:
            for sym in syms:
                out.append({"date": d, "symbol": sym, "weight": 0.05})
        return pd.DataFrame(out)

    card = _make_card(strategy_id="tamper_test", hold_days=20)
    out_dir = tmp_path / "eval_out"
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=builder,
        ortho_scope="standalone_new_track",
        output_dir=out_dir,
        ledger_path=tmp_path / "ledger.jsonl",
        benchmark_returns=pd.Series(0.0, index=dates),
        benchmark_name="ZERO",
    )
    assert pp.verdict == "PASS"
    pp_path = out_dir / "tamper_test_passport.json"
    assert verify_strategy_passport(pp_path).valid
    assert pp.preset_results["default"]["replay_carry_forward"] is True

    ret_file = out_dir / pp.preset_results["default"]["returns_path"]
    rdf = pd.read_parquet(ret_file)
    rdf["net_return_1x"] = 0.50
    rdf.to_parquet(ret_file, index=False)
    ver = verify_strategy_passport(pp_path)
    assert not ver.valid
    assert any("RETURNS_TAMPERED" in e for e in ver.errors)

    raw = json.loads(pp_path.read_text(encoding="utf-8"))
    raw.pop("expires_at", None)
    pp_no_exp = tmp_path / "no_exp_passport.json"
    pp_no_exp.write_text(json.dumps(raw), encoding="utf-8")
    ver_no_exp = verify_strategy_passport(pp_no_exp, verify_weights=False)
    assert not ver_no_exp.valid
    assert any("expires_at" in e for e in ver_no_exp.errors)

    port_no_exp = tmp_path / "port_no_exp.json"
    port_no_exp.write_text(
        json.dumps(
            {
                "schema_version": "portfolio_passport/1.0",
                "verdict": "PASS",
                "sleeves": [{"strategy_id": "a"}],
            }
        ),
        encoding="utf-8",
    )
    assert not verify_portfolio_passport(port_no_exp).valid


def test_portfolio_runner_expands_sparse_sleeves_and_rejects_negative_weights(
    tmp_path: Path,
) -> None:
    dates = pd.bdate_range("2025-01-02", periods=60)
    syms = [f"0000{i:02d}.SZ" for i in range(1, 21)]
    rng = np.random.default_rng(99)
    rows = []
    for sym in syms:
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.002, 0.007, len(dates)))
        for d, c in zip(dates, px):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": c,
                    "close": c,
                    "vwap": c,
                    "raw_close": c,
                    "industry": f"I{int(sym[:6]) % 5}",
                }
            )
    md = pd.DataFrame(rows)

    def sparse_builder(ctx):
        avail = sorted(pd.to_datetime(ctx.market_data["date"]).unique())
        out = []
        for d in avail[::20]:
            for sym in syms:
                out.append({"date": d, "symbol": sym, "weight": 0.05})
        return pd.DataFrame(out)

    card = _make_card(strategy_id="sparse_sleeve", hold_days=20, max_portfolio_weight=1.0)
    p_dir = tmp_path / "passports"
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=sparse_builder,
        ortho_scope="standalone_new_track",
        output_dir=p_dir,
        ledger_path=tmp_path / "ledger.jsonl",
        benchmark_returns=pd.Series(0.0, index=dates),
        benchmark_name="ZERO",
    )
    assert pp.verdict == "PASS"

    bad_port = evaluate_portfolio(
        profile_source={
            "portfolio_id": "bad_neg",
            "sleeves": [
                {"strategy_id": "sparse_sleeve", "preset": "default", "weight": -0.2},
                {"strategy_id": "sparse_sleeve", "preset": "default", "weight": 1.2},
            ],
        },
        passports_dir=p_dir,
        market_data=md,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "port_bad",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert bad_port.verdict == "REJECT"
    assert any("invalid sleeve weight" in r for r in bad_port.reasons)
    assert any("duplicate sleeve" in r for r in bad_port.reasons)

    good_port = evaluate_portfolio(
        profile_source={
            "portfolio_id": "good_sparse",
            "sleeves": [{"strategy_id": "sparse_sleeve", "preset": "default", "weight": 1.0}],
        },
        passports_dir=p_dir,
        market_data=md,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "port_good",
        ledger_path=tmp_path / "ledger.jsonl",
        benchmark_returns=pd.Series(0.0, index=dates),
    )
    assert good_port.verdict == "PASS"
    assert good_port.excess_cagr_2x > 0.10

    fpe_out = export_passports_for_fpe(
        passports_dir=p_dir,
        output_dir=tmp_path / "fpe_2x",
        scenario_id="se_2x",
    )
    pnl_df = pd.read_parquet(fpe_out.run_bundle_dir / "standalone_strategy_daily_pnl.parquet")
    assert not pnl_df.empty
    assert (pnl_df["scenario_id"] == "se_2x").all()


def test_bundle_deduplicates_dates_and_cli_filters_market_data_dates(tmp_path: Path) -> None:
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "bundle_meta.json").write_text(
        json.dumps({"bundle_version": "v1", "generated_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )
    df_dup = pd.DataFrame(
        {"date": ["2025-01-02", "2025-01-02", "2025-01-03"], "e1": [0.01, 0.02, 0.03]}
    )
    df_dup.to_parquet(bdir / "live_engine_returns.parquet", index=False)
    df_dup.rename(columns={"e1": "mkt"}).to_parquet(bdir / "pit_factors_5f.parquet", index=False)
    bundle = load_reference_bundle(bdir)
    assert len(bundle.live_engine_returns) == 2
    assert bundle.live_engine_returns.loc[pd.Timestamp("2025-01-02"), "e1"] == pytest.approx(0.02)

    md_path = tmp_path / "md.parquet"
    dates = pd.bdate_range("2024-01-02", periods=60)
    pd.DataFrame({"date": dates, "symbol": ["000001.SZ"] * 60, "close": 10.0}).to_parquet(
        md_path, index=False
    )
    sig_path = tmp_path / "sig.parquet"
    pd.DataFrame({"date": dates[:5], "symbol": ["000001.SZ"] * 5, "weight": 0.5}).to_parquet(
        sig_path, index=False
    )
    card_path = tmp_path / "card.yaml"
    card_path.write_text(
        "strategy_id: cli_dt\n"
        "track: low_freq\n"
        "rebalance_type: periodic\n"
        "execution_timing: t_close_to_t1_vwap\n"
        "required_data_feeds: [daily]\n"
        "max_portfolio_weight: 0.25\n"
        "signal_origin: non_factor\n"
        "tranche_divisor: 1\n",
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "check",
            "--signals",
            str(sig_path),
            "--card",
            str(card_path),
            "--market-data",
            str(md_path),
            "--start-date",
            "2024-02-01",
            "--end-date",
            "2024-03-01",
            "--ortho-scope",
            "standalone_new_track",
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--ledger-path",
            str(tmp_path / "cli_ledger.jsonl"),
        ]
    )
    assert rc in (0, 2)


def test_round4_gate1_fail_all_leaves_no_orphaned_files_or_pass_ledger(tmp_path: Path) -> None:
    dates = pd.bdate_range("2025-01-02", periods=60)
    syms = [f"0000{i:02d}.SZ" for i in range(1, 21)]
    rng = np.random.default_rng(7)
    rows = []
    for sym in syms:
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.002, 0.007, len(dates)))
        for d, c in zip(dates, px):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": c,
                    "close": c,
                    "vwap": c,
                    "raw_close": c,
                    "industry": f"I{int(sym[:6]) % 5}",
                }
            )
    md = pd.DataFrame(rows)

    def mixed_builder(ctx):
        if ctx.preset_params.get("bad"):
            return pd.DataFrame({"date": [dates[0]], "symbol": [syms[0]], "weight": [-0.5]})
        avail = sorted(pd.to_datetime(ctx.market_data["date"]).unique())
        out = []
        for d in avail[::20]:
            for sym in syms:
                out.append({"date": d, "symbol": sym, "weight": 0.05})
        return pd.DataFrame(out)

    card = _make_card(
        strategy_id="fail_all_atomicity",
        presets=(
            PresetSpec(name="good_preset", params={"bad": False}, tranche_divisor=1),
            PresetSpec(name="bad_preset", params={"bad": True}, tranche_divisor=1),
        ),
    )
    out_dir = tmp_path / "fail_all_out"
    ledger_path = tmp_path / "fail_all_ledger.jsonl"
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=mixed_builder,
        ortho_scope="standalone_new_track",
        output_dir=out_dir,
        ledger_path=ledger_path,
        benchmark_returns=pd.Series(0.0, index=dates),
        benchmark_name="ZERO",
    )
    assert pp.verdict == "REJECT"
    assert pp.approved_presets == ()
    assert pp.preset_results["good_preset"]["passed"] is False
    # Zero orphaned weights/returns parquet files on disk
    assert list((out_dir / "weights").glob("*.parquet")) == []
    assert list((out_dir / "returns").glob("*.parquet")) == []
    # Every ledger entry must be REJECT (no contradictory PASS)
    lines = [json.loads(x) for x in ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 2
    assert all(rec["verdict"] == "REJECT" for rec in lines)


def test_round4_path_traversal_yaml_root_bankruptcy_and_corrupt_fpe(tmp_path: Path) -> None:
    from strategy_evaluation.contracts.card import load_strategy_card
    from strategy_evaluation.execution.replay import _cagr, _max_dd

    # Path traversal blocked in StrategyCard, PresetSpec, and PortfolioRunner
    bad_card = _make_card(
        strategy_id="../escape",
        presets=(PresetSpec(name="bad/preset", tranche_divisor=1),),
    )
    errs = bad_card.validate()
    assert any("strategy_id contains forbidden path characters" in e for e in errs)
    assert any("contains forbidden path characters" in e for e in errs)

    yaml_list = tmp_path / "list.yaml"
    yaml_list.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_strategy_card(yaml_list)

    with pytest.raises(ValueError, match="forbidden path characters"):
        evaluate_portfolio(
            profile_source={"portfolio_id": "../evil", "sleeves": []},
            passports_dir=tmp_path,
            market_data=pd.DataFrame({"date": ["2025-01-02"], "symbol": ["000001.SZ"], "close": [10.0]}),
            ortho_scope="standalone_new_track",
            output_dir=tmp_path / "out",
            ledger_path=tmp_path / "ledger.jsonl",
        )

    # Bankruptcy math: two consecutive -1.5 returns must yield cagr=-1.0 and mdd=1.0
    bankrupt = pd.Series([-1.5, -1.5], index=pd.bdate_range("2025-01-02", periods=2))
    assert _cagr(bankrupt) == -1.0
    assert _max_dd(bankrupt) == 1.0

    # Inf price sanitized in prepare_market_panel
    md_inf = pd.DataFrame(
        {
            "date": pd.bdate_range("2025-01-02", periods=3),
            "symbol": ["000001.SZ"] * 3,
            "close": [10.0, float("inf"), 10.5],
        }
    )
    panel = prepare_market_panel(md_inf)
    assert np.isfinite(panel.ret_close.to_numpy()).all()

    # Gate 3 handles tz-aware + non-numeric columns in pit_factors_5f cleanly
    dates = pd.bdate_range("2025-01-02", periods=60)
    ex = pd.Series(0.001, index=dates)
    rep = ReplayResult(
        daily_returns_1x=ex,
        daily_returns_2x=ex,
        daily_returns_next_open=ex,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=ex,
        excess_returns_2x=ex,
        ann_turnover_1way=1.0,
        cagr_1x=0.2,
        excess_cagr_1x=0.2,
        excess_cagr_2x=0.18,
        sharpe_1x=2.0,
        max_drawdown_1x=0.01,
        fill_ratio_50w=0.98,
        fill_ratio_100w=0.99,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    f5 = pd.DataFrame(
        {"mkt": np.linspace(-0.01, 0.01, 60), "meta_label": ["x"] * 60},
        index=pd.bdate_range("2025-01-02", periods=60, tz="UTC"),
    )
    g3 = run_gate3(replay=rep, pit_factors_5f=f5, n_trials=1)
    assert np.isfinite(g3.nw_tstat)

    # FPE export handles corrupt JSON gracefully
    p_dir = tmp_path / "corrupt_passports"
    p_dir.mkdir()
    (p_dir / "broken_passport.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid PASS"):
        export_passports_for_fpe(passports_dir=p_dir, output_dir=tmp_path / "fpe_out")
    with pytest.raises(ValueError, match="malformed passport JSON"):
        export_passports_for_fpe(
            passports_dir=p_dir, output_dir=tmp_path / "fpe_out2", fail_on_invalid=True
        )


def test_r5_ew_benchmark_not_diluted_by_pre_ipo_stocks() -> None:
    """Pre-IPO stocks with NaN prices must not dilute EW_FullA benchmark with fake 0% returns."""
    dates = pd.bdate_range("2025-01-02", periods=10)
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "date": d,
                "symbol": "000001.SZ",
                "close": 10.0 * (1.01**i),
                "open": 10.0 * (1.01**i),
                "vwap": 10.0 * (1.01**i),
            }
        )
        if i >= 5:
            rows.append(
                {
                    "date": d,
                    "symbol": "000002.SZ",
                    "close": 20.0 * (1.01 ** (i - 5)),
                    "open": 20.0 * (1.01 ** (i - 5)),
                    "vwap": 20.0 * (1.01 ** (i - 5)),
                }
            )
    panel = prepare_market_panel(pd.DataFrame(rows))
    assert np.isclose(panel.ew_benchmark.iloc[2], 0.01, atol=1e-9)
    assert np.isclose(panel.ew_benchmark.iloc[8], 0.01, atol=1e-9)


def test_r5_carry_forward_precedence_with_hold_days_gt_1() -> None:
    """carry_forward=True must hold target portfolio until next rebalance even when hold_days > 1."""
    from strategy_evaluation.execution.replay import _expand_periodic_weights

    idx = pd.bdate_range("2025-01-02", periods=30)
    w_wide = pd.DataFrame(0.0, index=idx, columns=["000001.SZ"])
    w_wide.iloc[0, 0] = 0.5
    w_wide.iloc[25, 0] = 0.8
    exp = _expand_periodic_weights(w_wide, hold_days=20, carry_forward=True)
    assert np.allclose(exp.iloc[:25, 0], 0.5)
    assert np.allclose(exp.iloc[25:, 0], 0.8)


def test_r5_unified_tz_and_intraday_date_normalization() -> None:
    """Timezone-aware and intraday timestamps must align cleanly across replay, netting, and CLI."""
    dates = pd.bdate_range("2025-01-02", periods=10)
    md = pd.DataFrame(
        {
            "date": dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15),
            "symbol": "000001.SZ",
            "close": np.linspace(10.0, 11.0, len(dates)),
            "open": np.linspace(10.0, 11.0, len(dates)),
            "vwap": np.linspace(10.0, 11.0, len(dates)),
        }
    )
    w_tz = pd.DataFrame(
        {
            "date": [dates[0].tz_localize("UTC") + pd.Timedelta(hours=9)],
            "symbol": ["sz.000001"],
            "weight": [0.5],
        }
    )
    rep = run_strategy_replay(w_tz, md, ReplayConfig(carry_forward_weights=True, enforce_risk_caps=False))
    assert rep.active_days >= 8


def test_r5_malformed_builder_and_path_traversal_containment(tmp_path: Path) -> None:
    """Malformed builder outputs cleanly REJECT; path-traversal strategy_id never escapes output_dir."""
    dates = pd.bdate_range("2025-01-02", periods=10)
    md = pd.DataFrame(
        {
            "date": dates,
            "symbol": "000001.SZ",
            "close": np.linspace(10.0, 11.0, len(dates)),
            "open": np.linspace(10.0, 11.0, len(dates)),
            "vwap": np.linspace(10.0, 11.0, len(dates)),
        }
    )
    card = StrategyCard(
        strategy_id="bad_builder_r5",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("daily_ohlcv",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec(name="p1", tranche_divisor=1),),
    )
    pp = evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=lambda ctx: pd.DataFrame({"foo": [1]}),
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "bad_out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"

    evil_card = StrategyCard(
        strategy_id="../../escaped_r5",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("daily_ohlcv",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec(name="p1", tranche_divisor=1),),
    )
    out_d = tmp_path / "nested" / "out"
    pp_evil = evaluate_strategy(
        card=evil_card,
        market_data=md,
        mode="signals",
        signals_df=pd.DataFrame({"date": [dates[0]], "symbol": ["000001.SZ"], "weight": [0.5]}),
        ortho_scope="standalone_new_track",
        output_dir=out_d,
        ledger_path=tmp_path / "ledger2.jsonl",
    )
    assert pp_evil.verdict == "REJECT"
    assert not (tmp_path / "escaped_r5_passport.json").exists()
    assert any(out_d.glob("*_passport.json"))


def test_r5_passport_security_and_corrupt_ledger_resilience(tmp_path: Path) -> None:
    """Passport verifier blocks relative path traversal & malformed JSON; TrialLedger skips corrupt lines."""
    pp_trav = tmp_path / "trav_passport.json"
    pp_trav.write_text(
        json.dumps(
            {
                "schema_version": "strategy_passport/1.0",
                "verdict": "PASS",
                "mode": "entrypoint",
                "approved_presets": ["p1"],
                "expires_at": "2099-01-01T00:00:00+00:00",
                "preset_results": {
                    "p1": {"weights_path": "../../etc/passwd", "weights_sha256": "abc"}
                },
            }
        ),
        encoding="utf-8",
    )
    ver_t = verify_strategy_passport(pp_trav)
    assert not ver_t.valid and any("PATH_TRAVERSAL" in e for e in ver_t.errors)

    pp_bad = tmp_path / "corrupt_passport.json"
    pp_bad.write_text("{not valid json", encoding="utf-8")
    assert not verify_strategy_passport(pp_bad).valid
    assert not verify_portfolio_passport(pp_bad).valid

    ledger_file = tmp_path / "trial_ledger.jsonl"
    ledger_file.write_text('{"scope":"strategy","family_id":"f1","subject_id":"s1","preset_or_profile":"p1","verdict":"PASS","sharpe":1.5}\n{corrupt\n[1,2,3]\n', encoding="utf-8")
    ledger = TrialLedger(ledger_file)
    with pytest.warns(UserWarning):
        recs = ledger.load_records(scope="strategy", family_id="f1")
    assert len(recs) == 1
    rec = ledger.record(
        scope="strategy",
        family_id="f1",
        subject_id="s1",
        preset_or_profile="p2",
        verdict="REJECT",
        sharpe=float("nan"),
    )
    assert rec.sharpe == 0.0


def test_r5_gate3_bankruptcy_and_duplicate_inf_resilience() -> None:
    """Gate 3 handles duplicate indexes, +/-inf factors, and bankruptcy double-negatives safely."""
    from strategy_evaluation.gates.gate3_overfit_alpha import (
        _exclude_best_year_excess,
        _newey_west_alpha,
    )

    idx_dup = pd.DatetimeIndex(list(pd.bdate_range("2024-01-02", periods=60)) + [pd.Timestamp("2024-01-02")])
    y_bad = pd.Series(np.linspace(0.001, 0.002, len(idx_dup)), index=idx_dup)
    y_bad.iloc[5] = np.inf
    f_bad = pd.DataFrame({"mkt": np.linspace(0.0005, 0.001, len(idx_dup)), "txt": "abc"}, index=idx_dup)
    f_bad.iloc[3, 0] = -np.inf
    a, t = _newey_west_alpha(y_bad, f_bad)
    assert np.isfinite(a) and np.isfinite(t)

    ex_b, n_yr = _exclude_best_year_excess(
        pd.Series(
            [-1.5, -1.5, 0.01, 0.01],
            index=pd.to_datetime(["2023-01-03", "2023-01-04", "2024-01-03", "2024-01-04"]),
        )
    )
    assert n_yr == 2 and ex_b == -1.0


def test_r5_card_safe_weight_nan_bool_and_netting_industry_obs() -> None:
    """_safe_weight rejects NaN/bool; combine_sleeve_weights reports max_industry_observed when cap=1.0."""
    card = load_strategy_card(
        {
            "strategy_id": "nan_cap_test",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["daily_ohlcv"],
            "max_portfolio_weight": float("nan"),
            "max_single_stock_weight": True,
            "signal_origin": "non_factor",
            "presets": {"p1": "not_a_dict"},
            "tranche_divisor": 1,
        }
    )
    assert card.max_portfolio_weight == 0.25
    assert card.max_single_stock_weight == 0.06
    assert card.validate() == []

    res = combine_sleeve_weights(
        [
            PortfolioSleeveInput(
                "s1",
                "p1",
                1.0,
                pd.DataFrame({"date": [pd.Timestamp("2025-01-02")], "symbol": ["000001.SZ"], "weight": [0.05]}),
            )
        ],
        overlay=PortfolioOverlay(max_industry_weight=1.0),
        industries={"000001.SZ": "BANK"},
    )
    assert np.isclose(res.max_industry_observed, 0.05)


def test_r7_sizing_canonical_board_and_nan_cash_and_card_date_hash() -> None:
    """board_lot_rule canonicalizes sh./bj. prefixes; NaN cash returns 0 fill; YAML dates hash cleanly."""
    import datetime

    from strategy_evaluation.execution.sizing import board_lot_rule, size_target_portfolio

    assert board_lot_rule("sh.688001").board == "STAR"
    assert board_lot_rule("sh.688001").min_shares == 200
    assert board_lot_rule("bj.430001").board == "BSE"
    assert board_lot_rule("bj.430001").step_shares == 1

    sr_nan = size_target_portfolio(float("nan"), {"000001.SZ": 0.05}, {"000001.SZ": 10.0})
    assert sr_nan.fill_ratio == 0.0 and sr_nan.shares == {}

    sr_inf_w = size_target_portfolio(500_000.0, {"000001.SZ": float("inf")}, {"000001.SZ": 10.0})
    assert sr_inf_w.shares == {}

    c_date = load_strategy_card(
        {
            "strategy_id": "yaml_date_param",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["daily_ohlcv"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "presets": [
                {"name": "p1", "tranche_divisor": 1, "params": {"as_of": datetime.date(2025, 1, 1)}}
            ],
        }
    )
    sha = compute_logic_sha256(None, c_date)
    assert len(sha) == 64


def test_r8_gate4_non_numeric_live_cols_and_builder_mutation_isolation(tmp_path: Path) -> None:
    """Gate 4 ignores non-numeric metadata columns in live_engine_returns; runner isolates market_data."""
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(7)
    r_cand = pd.Series(rng.normal(0.001, 0.01, len(dates)), index=dates)
    live_df = pd.DataFrame(
        {"eng_a": rng.normal(0.0005, 0.01, len(dates)), "regime_label": ["BULL"] * len(dates)},
        index=dates,
    )
    bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=live_df,
        pit_factors_5f=pd.DataFrame(),
        production_feeds_catalog=frozenset(),
        bundle_meta={"bundle_version": "r8"},
        age_days=0,
        is_stale=False,
    )
    rep = ReplayResult(
        daily_returns_1x=r_cand,
        daily_returns_2x=r_cand,
        daily_returns_next_open=r_cand,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=r_cand,
        excess_returns_2x=r_cand,
        ann_turnover_1way=1.0,
        cagr_1x=0.1,
        excess_cagr_1x=0.1,
        excess_cagr_2x=0.08,
        sharpe_1x=1.5,
        max_drawdown_1x=0.05,
        fill_ratio_50w=1.0,
        fill_ratio_100w=1.0,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
    )
    g4 = run_gate4(replay=rep, reference_bundle=bundle, ortho_scope="incremental")
    assert np.isfinite(g4.max_corr) and np.isfinite(g4.delta_sharpe_full)

    # Cash sweep symbol canonicalization in portfolio_netting
    res = combine_sleeve_weights(
        [
            PortfolioSleeveInput(
                "s1",
                "p1",
                1.0,
                pd.DataFrame({"date": [dates[0]], "symbol": ["000001.SZ"], "weight": [0.05]}),
            )
        ],
        overlay=PortfolioOverlay(cash_sweep_symbol="sh.511880"),
    )
    assert "511880.SH" in set(res.combined_weights["symbol"])

    # In-place market_data mutation in builder must not corrupt caller DataFrame
    md = pd.DataFrame(
        {
            "date": dates[:10],
            "symbol": "000001.SZ",
            "close": np.linspace(10.0, 11.0, 10),
            "open": np.linspace(10.0, 11.0, 10),
            "vwap": np.linspace(10.0, 11.0, 10),
        }
    )
    orig_cols = list(md.columns)

    def mutating_builder(ctx):
        ctx.market_data["injected_col"] = 999
        return pd.DataFrame({"date": [dates[0]], "symbol": ["000001.SZ"], "weight": [0.05]})

    card = _make_card(strategy_id="mut_iso", signal_origin="non_factor", factor_deps=())
    evaluate_strategy(
        card=card,
        market_data=md,
        mode="entrypoint",
        builder=mutating_builder,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "mut_out",
        ledger_path=tmp_path / "mut.jsonl",
    )
    assert list(md.columns) == orig_cols


def test_r9_numerical_ssot_all_nan_inf_and_overflow_safety() -> None:
    """Replay math SSOT and Gate 3 helpers remain strictly finite & warning-free on NaN/Inf/huge returns."""
    from strategy_evaluation.execution.replay import _cagr, _cum_return, _max_dd, _sharpe
    from strategy_evaluation.gates.gate3_overfit_alpha import (
        _block_placebo_pvalue,
        _cscv_pbo_proxy,
        _deflated_sharpe_blp,
        _rolling_decay_status,
    )

    idx = pd.bdate_range("2025-01-02", periods=60)
    for ser in (
        pd.Series(np.nan, index=idx),
        pd.Series(np.inf, index=idx),
        pd.Series([100.0] * 60, index=idx),
        pd.Series([-1.5] * 60, index=idx),
    ):
        for fn in (_cagr, _sharpe, _max_dd, _cum_return, _cscv_pbo_proxy, _block_placebo_pvalue):
            assert np.isfinite(fn(ser))
        assert np.isfinite(_deflated_sharpe_blp(ser, n_trials=5))
        assert _rolling_decay_status(ser) in ("HEALTHY", "WATCH", "RETIRE_CANDIDATE")
