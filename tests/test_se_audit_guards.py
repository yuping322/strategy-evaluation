"""Deterministic boundary unit tests and repo-wide AST contract guards for SE audit."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.cli import _load_market_data_from_args
from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.contracts.factor_manifest import load_factor_manifest
from strategy_evaluation.data.qdata_lake import load_qdata_market_panel, load_qdata_table
from strategy_evaluation.execution.portfolio_netting import (
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    _cagr,
    _cum_return,
    _max_dd,
    _sharpe,
    prepare_market_panel,
    run_strategy_replay,
)
from strategy_evaluation.execution.sizing import size_target_portfolio
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import (
    _block_placebo_pvalue,
    _deflated_sharpe_blp,
    _newey_west_alpha,
    run_gate3,
)
from strategy_evaluation.gates.gate4_orthogonality import run_gate4
from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "strategy_evaluation"

FORBIDDEN_CROSS_REPO_IMPORTS = frozenset(
    {
        "short_alpha_admission",
        "short_alpha_admission_extensions",
        "factor_portfolio_engine",
        "strategy_builder",
        "factor_evaluation",
        "qsearch",
        "analysis_v2",
    }
)


# ---------------------------------------------------------------------------
# 1. Signal & Execution Timing, Market Panel & Empty-Pool Cash Degradation
# ---------------------------------------------------------------------------


def test_replay_config_rejects_unknown_execution_timing_and_non_bool_flags() -> None:
    for bad_timing in ("t_close_to_t_close", "same_day", "next_close", "", "t_close_to_t1_opne"):
        with pytest.raises(ValueError, match="execution_timing"):
            ReplayConfig(execution_timing=bad_timing)

    with pytest.raises(ValueError, match="carry_forward_weights"):
        ReplayConfig(carry_forward_weights=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="enforce_risk_caps"):
        ReplayConfig(enforce_risk_caps="true")  # type: ignore[arg-type]


def test_prepare_market_panel_fail_closed_on_malformed_inputs() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_market_panel(pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"]}))

    dup_cols_df = pd.DataFrame([[1, 2, 3, 4]], columns=["date", "symbol", "close", "close"])
    with pytest.raises(ValueError, match="duplicate column"):
        prepare_market_panel(dup_cols_df)

    with pytest.raises(ValueError, match="NaT"):
        prepare_market_panel(
            pd.DataFrame({"date": [pd.Timestamp("2024-01-02"), pd.NaT], "symbol": ["000001.SZ", "000002.SZ"], "close": [10.0, 11.0]})
        )

    with pytest.raises(ValueError, match="blank symbol"):
        prepare_market_panel(
            pd.DataFrame({"date": ["2024-01-02"], "symbol": ["   "], "close": [10.0]})
        )


def test_run_strategy_replay_empty_pool_and_all_blocked_degrade_to_cash() -> None:
    dates = pd.bdate_range("2024-01-02", periods=10)
    md = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["000001.SZ"] * 10,
            "open": np.linspace(10.0, 11.0, 10),
            "close": np.linspace(10.0, 11.0, 10),
            "vwap": np.linspace(10.0, 11.0, 10),
            "is_limit_up": [True] * 10,
        }
    )
    # Empty candidate pool
    res_empty = run_strategy_replay(pd.DataFrame(columns=["date", "symbol", "weight"]), md)
    assert res_empty.active_days == 0
    assert res_empty.cagr_1x == 0.0
    assert res_empty.sharpe_1x == 0.0
    assert res_empty.max_drawdown_1x == 0.0
    assert np.isfinite(res_empty.excess_cagr_2x)

    # All buys blocked by limit-up
    w_df = pd.DataFrame({"date": dates[:-1], "symbol": ["000001.SZ"] * 9, "weight": [0.05] * 9})
    res_blocked = run_strategy_replay(w_df, md)
    assert res_blocked.active_days == 0
    assert res_blocked.blocked_buy_events == 9
    assert res_blocked.blocked_buy_rate == 1.0
    assert res_blocked.sharpe_1x == 0.0
    assert res_blocked.max_drawdown_1x == 0.0

    # Missing required columns / NaT date fail closed
    with pytest.raises(ValueError, match="missing required columns"):
        run_strategy_replay(pd.DataFrame({"date": dates, "symbol": ["000001.SZ"] * 10}), md)
    with pytest.raises(ValueError, match="NaT"):
        run_strategy_replay(pd.DataFrame({"date": [pd.NaT], "symbol": ["000001.SZ"], "weight": [0.05]}), md)


# ---------------------------------------------------------------------------
# 2. Sizing & Portfolio Netting Fail-Closed
# ---------------------------------------------------------------------------


def test_sizing_rejects_invalid_parameters() -> None:
    tw = {"000001.SZ": 0.05}
    px = {"000001.SZ": 10.0}
    with pytest.raises(ValueError, match="cash_buffer"):
        size_target_portfolio(500_000.0, tw, px, cash_buffer=float("nan"))
    with pytest.raises(ValueError, match="cash_buffer"):
        size_target_portfolio(500_000.0, tw, px, cash_buffer=1.0)
    with pytest.raises(ValueError, match="tranche_divisor"):
        size_target_portfolio(500_000.0, tw, px, tranche_divisor=0)
    with pytest.raises(ValueError, match="tranche_divisor"):
        size_target_portfolio(500_000.0, tw, px, tranche_divisor=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="commission_rate"):
        size_target_portfolio(500_000.0, tw, px, commission_rate=-0.001)
    with pytest.raises(ValueError, match="min_commission"):
        size_target_portfolio(500_000.0, tw, px, min_commission=-5.0)


def test_portfolio_netting_rejects_bool_weights_and_blank_cash_sweep() -> None:
    bool_w = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [True]})
    with pytest.raises(ValueError, match="boolean"):
        combine_sleeve_weights([PortfolioSleeveInput("s1", "p1", 0.5, bool_w)])

    empty_w = pd.DataFrame(columns=["date", "symbol", "weight"])
    with pytest.raises(ValueError, match="cash_sweep_symbol"):
        combine_sleeve_weights(
            [PortfolioSleeveInput("s1", "p1", 0.5, empty_w)],
            overlay=PortfolioOverlay(cash_sweep_symbol="   "),
        )

    res = combine_sleeve_weights(
        [PortfolioSleeveInput("s1", "p1", 0.5, empty_w)],
        overlay=PortfolioOverlay(cash_sweep_symbol="511880.SH"),
    )
    assert res.combined_weights.empty
    assert list(res.combined_weights.columns) == ["date", "symbol", "weight"]
    assert res.max_gross_exposure_observed == 0.0


# ---------------------------------------------------------------------------
# 3. Metrics Chronological Ordering, Deduplication & Degenerate Series Guards
# ---------------------------------------------------------------------------


def test_return_metrics_sort_and_deduplicate_dates() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    chrono = pd.Series([0.50, -0.50, 0.50], index=dates)
    unsorted = chrono.iloc[[1, 0, 2]]
    assert _max_dd(unsorted) == pytest.approx(_max_dd(chrono))
    assert _cagr(unsorted) == pytest.approx(_cagr(chrono))
    assert _cum_return(unsorted) == pytest.approx(_cum_return(chrono))
    assert _sharpe(unsorted) == pytest.approx(_sharpe(chrono))

    dup = pd.Series(
        [0.10, 0.05, -0.02],
        index=pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
    )
    dedup = pd.Series([0.05, -0.02], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert _cagr(dup) == pytest.approx(_cagr(dedup))
    assert _max_dd(dup) == pytest.approx(_max_dd(dedup))


def test_gate3_degenerate_constant_and_zero_residual_guards() -> None:
    idx = pd.bdate_range("2024-01-02", periods=60)
    const_pos = pd.Series(0.001, index=idx)
    assert _block_placebo_pvalue(const_pos) == 1.0
    assert _deflated_sharpe_blp(const_pos, n_trials=1) == 0.0

    # Near-constant series must never emit RuntimeWarning
    near_const = pd.Series(1.0 + np.linspace(0.0, 1e-11, 60), index=idx)
    dsr_val = _deflated_sharpe_blp(near_const, n_trials=1)
    assert np.isfinite(dsr_val)

    # Zero-residual exact factor fit must not explode tstat to 1e5+
    f = pd.DataFrame({"mkt": np.linspace(-0.02, 0.02, 60)}, index=idx)
    y_exact = pd.Series(0.0005 + 1.0 * f["mkt"].to_numpy(), index=idx)
    alpha_ann, tstat = _newey_west_alpha(y_exact, f)
    assert np.isfinite(alpha_ann)
    assert tstat == 0.0

    # DSR must be invariant to shuffled input dates
    rng = np.random.default_rng(42)
    r_chrono = pd.Series(rng.normal(0.001, 0.01, size=80), index=pd.bdate_range("2024-01-02", periods=80))
    r_shuf = r_chrono.sample(frac=1.0, random_state=7)
    assert _deflated_sharpe_blp(r_shuf, n_trials=5) == pytest.approx(_deflated_sharpe_blp(r_chrono, n_trials=5))


def test_gates_reject_nan_thresholds_and_invalid_fpe_window() -> None:
    dates = pd.bdate_range("2024-01-02", periods=30)
    md = pd.DataFrame({"date": dates, "symbol": ["000001.SZ"] * 30, "close": np.linspace(10.0, 12.0, 30)})
    replay = run_strategy_replay(pd.DataFrame(columns=["date", "symbol", "weight"]), md)
    card = load_strategy_card(
        {
            "strategy_id": "g_param_test",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["stock_daily"],
            "signal_origin": "non_factor",
            "max_portfolio_weight": 0.25,
            "presets": {"default": {"tranche_divisor": 1, "params": {}}},
        }
    )

    with pytest.raises(ValueError, match="min_fill_ratio"):
        run_gate2(card=card, replay=replay, min_fill_ratio=float("nan"))

    with pytest.raises(ValueError, match="pbo_cap"):
        run_gate3(replay=replay, pit_factors_5f=None, pbo_cap=float("nan"))

    with pytest.raises(ValueError, match="fpe_window_days"):
        run_gate4(replay=replay, reference_bundle=None, ortho_scope="standalone_new_track", fpe_window_days=0)


# ---------------------------------------------------------------------------
# 4. Card, Manifest, QData, Portfolio Runner & CLI Fail-Closed
# ---------------------------------------------------------------------------


def test_card_rejects_unknown_entry_model_float_hold_days_and_bad_tranche() -> None:
    base = {
        "strategy_id": "saa_bad_entry",
        "schema_version": "strategy_card/1.1",
        "data": {"sources": ["stock_daily"]},
        "execution": {"entry_model": "same_day_close"},
        "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
    }
    card = load_strategy_card(base)
    assert any("execution_timing" in e for e in card.validate())

    card_hd = load_strategy_card({**base, "execution": {"entry_model": "next_open"}, "hold_days": 1.5})
    assert any("hold_days" in e for e in card_hd.validate())

    card_td = load_strategy_card(
        {
            "strategy_id": "bad_td",
            "track": "event_pulse",
            "rebalance_type": "event",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": "stock_daily",
            "signal_origin": "non_factor",
            "max_portfolio_weight": 0.25,
            "presets": {"p1": {"tranche_divisor": 1.5, "params": {}}},
        }
    )
    assert card_td.required_data_feeds == ("stock_daily",)
    assert any("tranche_divisor" in e for e in card_td.validate())


def test_factor_manifest_rejects_float_eval_window_days() -> None:
    with pytest.raises(ValueError, match="exact integer"):
        load_factor_manifest(
            {
                "schema_version": "factor_manifest/1.0",
                "factors": {
                    "f1": {
                        "route": "MAIN_POOL",
                        "direction": 1,
                        "best_horizon": 5,
                        "gate6_pass": True,
                        "eval_window_days": 120.5,
                    }
                },
            }
        )


def test_qdata_rejects_inverted_date_range_and_handles_zero_vol_without_warning(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "not-a-date"],
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "open": [10.0, 10.0, 10.0],
            "high": [10.5, 10.0, 10.0],
            "low": [9.8, 10.0, 10.0],
            "close": [10.2, 10.0, 10.0],
            "volume": [1000.0, 0.0, 100.0],
            "amount": [10100.0, 0.0, 1000.0],
        }
    )
    df.to_parquet(tmp_path / "stock_daily.parquet", index=False)

    with pytest.raises(ValueError, match="start_date"):
        load_qdata_table(tmp_path, "stock_daily", start_date="2024-02-01", end_date="2024-01-01")

    panel = load_qdata_market_panel(tmp_path, basic_table=None, adj_table=None)
    assert len(panel) == 2
    assert panel["date"].notna().all()


def test_evaluate_portfolio_rejects_mutual_exclusion_and_unknown_overlay_keys(tmp_path: Path) -> None:
    md = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "close": [10.0]})
    with pytest.raises(ValueError, match="only one"):
        evaluate_portfolio(
            profile_source={"portfolio_id": "p1", "sleeves": []},
            fpe_release_path=tmp_path / "rel.json",
            passports_dir=tmp_path,
            market_data=md,
        )

    with pytest.raises(ValueError, match="Unknown portfolio overlay keys"):
        evaluate_portfolio(
            profile_source={"portfolio_id": "p1", "overlay": {"max_single_weight": 0.05}, "sleeves": []},
            passports_dir=tmp_path,
            market_data=md,
        )


def test_cli_load_market_data_rejects_inverted_dates_and_supports_trade_date(tmp_path: Path) -> None:
    pq = tmp_path / "md.parquet"
    pd.DataFrame(
        {"trade_date": ["2024-01-02", "2024-01-03", "2024-01-04"], "symbol": ["000001.SZ"] * 3, "close": [10.0, 10.1, 10.2]}
    ).to_parquet(pq, index=False)

    bad_args = argparse.Namespace(market_data=str(pq), qdata_root=None, start_date="2024-01-05", end_date="2024-01-02")
    with pytest.raises(ValueError, match="--start-date"):
        _load_market_data_from_args(bad_args)

    ok_args = argparse.Namespace(market_data=str(pq), qdata_root=None, start_date="2024-01-03", end_date="2024-01-03")
    filtered = _load_market_data_from_args(ok_args)
    assert len(filtered) == 1


# ---------------------------------------------------------------------------
# 5. Full-Repo AST Contract Guards
# ---------------------------------------------------------------------------


def test_ast_zero_cross_repo_imports() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_CROSS_REPO_IMPORTS:
                        violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in FORBIDDEN_CROSS_REPO_IMPORTS:
                    violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {node.module}")
    assert violations == [], f"Forbidden cross-repo imports detected: {violations}"


def test_ast_strict_json_and_ssot_date_parsing_guards() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                    if node.func.attr == "loads" and py_file.name not in ("_json.py", "_normalize.py"):
                        violations.append(f"RAW_JSON_LOADS: {rel}:{node.lineno}")
                    if node.func.attr == "dumps":
                        kw = {k.arg: k.value for k in node.keywords}
                        allow_nan = kw.get("allow_nan")
                        if not (isinstance(allow_nan, ast.Constant) and allow_nan.value is False):
                            violations.append(f"JSON_DUMPS_MISSING_ALLOW_NAN_FALSE: {rel}:{node.lineno}")
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "pd"
                    and node.func.attr == "to_datetime"
                    and py_file.name != "_normalize.py"
                ):
                    violations.append(f"RAW_TO_DATETIME: {rel}:{node.lineno}")
    assert violations == [], f"AST contract guard violations: {violations}"


# ---------------------------------------------------------------------------
# 6. Round 4 Comprehensive Boundary & Fail-Closed Guards
# ---------------------------------------------------------------------------


def test_gate1_rejects_invalid_mode_and_nan_unknown_share() -> None:
    from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
    from strategy_evaluation.gates.gate1_contract_causality import run_gate1

    card = StrategyCard(
        strategy_id="g1_guard_v1",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        signal_origin="non_factor",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        presets=(PresetSpec(name="default", params={}),),
    )
    w = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.05]})
    md = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "close": [10.0]})

    with pytest.raises(ValueError, match="Gate 1 mode"):
        run_gate1(card=card, preset=card.presets[0], weights_df=w, market_data=md, mode="entry_point")

    with pytest.raises(ValueError, match="max_unknown_symbol_weight_share"):
        run_gate1(
            card=card,
            preset=card.presets[0],
            weights_df=w,
            market_data=md,
            mode="signals",
            max_unknown_symbol_weight_share=float("nan"),
        )


def test_replay_and_protocol_reject_bool_numeric_and_duplicate_columns() -> None:
    from strategy_evaluation.contracts.protocol import validate_target_weights_frame

    md_bool = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "close": [True]})
    with pytest.raises(ValueError, match="cannot contain boolean"):
        prepare_market_panel(md_bool)

    md_ok = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=5).repeat(2), "symbol": ["000001.SZ", "000002.SZ"] * 5, "close": [10.0] * 10})
    w_bool = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [True]})
    with pytest.raises(ValueError, match="cannot contain boolean"):
        run_strategy_replay(w_bool, md_ok)

    w_dup = pd.DataFrame([[pd.Timestamp("2024-01-02"), "000001.SZ", 0.05, 0.05]], columns=["date", "symbol", "weight", "weight"])
    _, errs = validate_target_weights_frame(w_dup)
    assert any("duplicate column names" in e for e in errs)
    with pytest.raises(ValueError, match="duplicate column names"):
        run_strategy_replay(w_dup, md_ok)

    w_ok = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.05]})
    b_bool = pd.Series([True, False], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    with pytest.raises(ValueError, match="benchmark_returns cannot contain boolean"):
        run_strategy_replay(w_ok, md_ok, ReplayConfig(benchmark_returns=b_bool))


def test_runner_and_portfolio_runner_fail_closed_on_scope_and_unknown_profile_keys(tmp_path: Path) -> None:
    from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
    from strategy_evaluation.gates.portfolio_runner import load_fpe_release_as_profile
    from strategy_evaluation.gates.runner import evaluate_strategy

    md = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=5).repeat(2), "symbol": ["000001.SZ", "000002.SZ"] * 5, "close": [10.0] * 10})
    card = StrategyCard(
        strategy_id="r4_scope_v1",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        signal_origin="non_factor",
        required_data_feeds=("stock_daily",),
        max_portfolio_weight=0.25,
        presets=(PresetSpec(name="default", params={}),),
    )
    with pytest.raises(ValueError, match="ortho_scope"):
        evaluate_strategy(
            card=card,
            market_data=md,
            mode="signals",
            signals_df=pd.DataFrame({"date": ["2024-01-02"], "symbol": ["000001.SZ"], "weight": [0.05]}),
            ortho_scope="bad_scope",
            output_dir=tmp_path / "out",
            ledger_path=tmp_path / "ledger.jsonl",
        )

    with pytest.raises(ValueError, match="Unknown portfolio profile keys"):
        evaluate_portfolio(
            profile_source={"portfolio_id": "p1", "sleevs": []},
            passports_dir=tmp_path,
            market_data=md,
        )

    rel_bad = tmp_path / "bad_release.json"
    rel_bad.write_text('{"decision_level": "STRATEGY_BUDGET", "allocations": {"a": 1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="allocations"):
        load_fpe_release_as_profile(rel_bad, passports_dir=tmp_path)

    rel_bad_sel = tmp_path / "bad_sel.json"
    rel_bad_sel.write_text(
        '{"decision_level": "STRATEGY_BUDGET", "allocations": [{"strategy_id": "s1", "allocation": 0.2, "selected": "false"}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="selected"):
        load_fpe_release_as_profile(rel_bad_sel, passports_dir=tmp_path)


def test_bundle_fpe_export_and_trial_ledger_fail_closed(tmp_path: Path) -> None:
    from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
    from strategy_evaluation.bundle.reference import load_reference_bundle
    from strategy_evaluation.ledger.trial_ledger import TrialLedger

    with pytest.raises(ValueError, match="ttl_days"):
        load_reference_bundle(tmp_path, ttl_days=-1)
    with pytest.raises(ValueError, match="ttl_days"):
        load_reference_bundle(tmp_path, ttl_days=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="verify_weights must be a bool"):
        export_passports_for_fpe(
            passports_dir=tmp_path,
            output_dir=tmp_path / "fpe_out",
            verify_weights="yes",  # type: ignore[arg-type]
        )

    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError, match="TrialLedger scope"):
        ledger.record(
            scope="invalid_scope",
            family_id="fam",
            subject_id="sub",
            preset_or_profile="p1",
            verdict="REJECT",
            sharpe=0.0,
        )
    with pytest.raises(ValueError, match="TrialLedger scope"):
        ledger.load_records(scope="invalid_scope")


def test_ast_no_global_numpy_rng_state() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
                if (
                    isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "np"
                    and node.value.attr == "random"
                    and node.attr != "default_rng"
                ):
                    violations.append(f"GLOBAL_NP_RANDOM: {rel}:{node.lineno} (np.random.{node.attr})")
    assert violations == [], f"Global NumPy RNG calls detected (use np.random.default_rng): {violations}"


# ---------------------------------------------------------------------------
# 7. Round 5 Duplicate-Column, Null-Symbol & Gate4 Threshold Guards
# ---------------------------------------------------------------------------


def test_round5_gate3_gate4_netting_replay_dup_cols_null_symbol_and_thresholds(tmp_path: Path) -> None:
    from strategy_evaluation.bundle.reference import ReferenceBundle
    from strategy_evaluation.execution.portfolio_netting import (
        PortfolioSleeveInput,
        combine_sleeve_weights,
    )
    from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
    from strategy_evaluation.gates.gate4_orthogonality import run_gate4

    dates = pd.bdate_range("2024-01-02", periods=60)
    md = pd.DataFrame({
        "date": dates.repeat(2),
        "symbol": ["000001.SZ", "000002.SZ"] * 60,
        "close": np.linspace(10.0, 12.0, 120),
    })
    w_ok = pd.DataFrame({"date": dates, "symbol": ["000001.SZ"] * 60, "weight": [0.05] * 60})
    rep = run_strategy_replay(w_ok, md)

    # Gate 3 rejects duplicate columns in pit_factors_5f
    f_dup = pd.DataFrame(np.zeros((60, 2)), index=dates, columns=["mkt", "mkt"])
    with pytest.raises(ValueError, match="pit_factors_5f contains duplicate column names"):
        run_gate3(replay=rep, pit_factors_5f=f_dup, n_trials=1)

    # Gate 4 rejects NaN min_delta thresholds, inverted corr caps, and duplicate live columns
    with pytest.raises(ValueError, match="min_delta_sr_when_corr_high"):
        run_gate4(replay=rep, reference_bundle=None, ortho_scope="standalone_new_track", min_delta_sr_when_corr_high=float("nan"))
    with pytest.raises(ValueError, match="corr_hard_cap"):
        run_gate4(replay=rep, reference_bundle=None, ortho_scope="standalone_new_track", corr_hard_cap=0.90, corr_extreme_cap=0.80)

    live_dup = pd.DataFrame(np.random.default_rng(1).normal(0.0, 0.01, size=(60, 2)), index=dates, columns=["eng_a", "eng_a"])
    bundle_dup = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=live_dup,
        pit_factors_5f=pd.DataFrame(),
        production_feeds_catalog=frozenset(),
        bundle_meta={},
        age_days=0,
        is_stale=False,
    )
    with pytest.raises(ValueError, match="live_engine_returns contains duplicate column names"):
        run_gate4(replay=rep, reference_bundle=bundle_dup, ortho_scope="incremental")

    # portfolio_netting & replay reject duplicate columns and null/blank symbols
    w_dup = pd.DataFrame([[dates[0], "000001.SZ", 0.05, 0.05]], columns=["date", "symbol", "weight", "weight"])
    with pytest.raises(ValueError, match="duplicate column names"):
        combine_sleeve_weights([PortfolioSleeveInput("s1", "p1", 0.5, w_dup)])

    w_null_sym = pd.DataFrame({"date": [dates[0]], "symbol": [None], "weight": [0.05]})
    with pytest.raises(ValueError, match="null or blank symbol"):
        combine_sleeve_weights([PortfolioSleeveInput("s1", "p1", 0.5, w_null_sym)])
    with pytest.raises(ValueError, match="null or blank symbol"):
        run_strategy_replay(w_null_sym, md)


# ---------------------------------------------------------------------------
# Round 6: Sizing fail-closed, NW n_eff NaN/inf, Gate 4 NaT, Overlay & Manifest
# ---------------------------------------------------------------------------


def test_round6_sizing_fail_closed_and_cash_buffer_fidelity() -> None:
    from strategy_evaluation.execution.sizing import (
        apply_weight_caps,
        compute_commission,
        round_buy_shares,
        size_target_portfolio,
    )

    # apply_weight_caps must fail closed on NaN / <=0 / bool caps (never silently bypass)
    with pytest.raises(ValueError, match="max_single_stock_weight"):
        apply_weight_caps({"000001.SZ": 0.5}, max_single_stock_weight=float("nan"))
    with pytest.raises(ValueError, match="max_industry_weight"):
        apply_weight_caps({"000001.SZ": 0.5}, {"000001.SZ": "Bank"}, max_industry_weight=float("nan"))
    with pytest.raises(ValueError, match="max_single_stock_weight"):
        apply_weight_caps({"000001.SZ": 0.5}, max_single_stock_weight=0.0)

    # compute_commission must fail closed on NaN/negative/bool fee rates
    with pytest.raises(ValueError, match="commission_rate"):
        compute_commission(10000.0, commission_rate=float("nan"))
    with pytest.raises(ValueError, match="commission_rate"):
        compute_commission(10000.0, commission_rate=-0.001)
    with pytest.raises(ValueError, match="min_commission"):
        compute_commission(10000.0, min_commission=-5.0)
    with pytest.raises(ValueError, match="stamp_duty_rate"):
        compute_commission(10000.0, is_sell=True, stamp_duty_rate=-0.001)
    assert compute_commission(True) == 0.0  # type: ignore[arg-type]

    # round_buy_shares rejects boolean price / notional
    assert round_buy_shares("000001.SZ", 10000.0, True) == (0, "INVALID_PRICE")  # type: ignore[arg-type]
    assert round_buy_shares("000001.SZ", True, 10.0) == (0, None)  # type: ignore[arg-type]

    # size_target_portfolio must honor cash_buffer in (0.5, 1.0) without silent clamp at 0.5
    res = size_target_portfolio(
        100_000.0,
        {"000001.SZ": 1.0},
        {"000001.SZ": 10.0},
        max_single_stock_weight=1.0,
        cash_buffer=0.80,
    )
    assert res.shares == {"000001.SZ": 1900}
    assert res.invested_notional == pytest.approx(19_000.0)
    assert res.invested_notional + res.total_commission <= 20_000.0


def test_round6_neff_nan_inf_gate4_nat_overlay_and_manifest(tmp_path: Path) -> None:
    from strategy_evaluation.bundle.reference import ReferenceBundle
    from strategy_evaluation.contracts.factor_manifest import load_factor_manifest
    from strategy_evaluation.execution.portfolio_netting import PortfolioOverlay
    from strategy_evaluation.execution.replay import ReplayResult
    from strategy_evaluation.gates.gate3_overfit_alpha import _effective_sample_size_nw
    from strategy_evaluation.gates.gate4_orthogonality import run_gate4

    # _effective_sample_size_nw must never emit RuntimeWarning on NaN/±inf
    r_bad = np.array([0.01, np.nan, np.inf, -np.inf] * 15, dtype=float)
    n_eff = _effective_sample_size_nw(r_bad)
    assert np.isfinite(n_eff) and n_eff >= 5.0

    # Gate 4 must drop NaT index entries instead of matching NaT == NaT
    dates = pd.bdate_range("2024-01-02", periods=20)
    rng = np.random.default_rng(7)
    idx_nat = pd.DatetimeIndex([pd.NaT] + list(dates[1:]))  # only 19 valid dates + 1 NaT
    r_nat = pd.Series(rng.normal(0.001, 0.01, 20), index=idx_nat)
    live_nat = pd.DataFrame({"eng1": rng.normal(0.0, 0.01, 20)}, index=idx_nat)
    bundle = ReferenceBundle(
        bundle_dir=tmp_path,
        live_engine_returns=live_nat,
        pit_factors_5f=pd.DataFrame(),
        production_feeds_catalog=frozenset(),
        bundle_meta={},
        age_days=0,
        is_stale=False,
    )
    rep = ReplayResult(
        daily_returns_1x=r_nat,
        daily_returns_2x=r_nat,
        daily_returns_next_open=r_nat,
        benchmark_returns=pd.Series(0.0, index=dates),
        excess_returns_1x=r_nat,
        excess_returns_2x=r_nat,
        ann_turnover_1way=1.0,
        cagr_1x=0.1,
        excess_cagr_1x=0.1,
        excess_cagr_2x=0.1,
        sharpe_1x=1.0,
        max_drawdown_1x=0.1,
        fill_ratio_50w=1.0,
        fill_ratio_100w=1.0,
        non_high_price_lot_too_small_rate=0.0,
        next_open_decay_ratio=0.0,
        illiquid_weight_share=0.0,
        blocked_buy_events=0,
        locked_sell_events=0,
        benchmark_name="EW_FullA",
    )
    g4_res = run_gate4(replay=rep, reference_bundle=bundle, ortho_scope="incremental")
    # After dropping NaT, only 19 overlapping days remain (< 20 threshold)
    assert not g4_res.passed
    assert any("ORTHO_INSUFFICIENT_OVERLAP" in r for r in g4_res.reasons)

    # PortfolioOverlay fails closed at construction
    with pytest.raises(ValueError, match="max_single_stock_weight"):
        PortfolioOverlay(max_single_stock_weight=float("nan"))
    with pytest.raises(ValueError, match="overlap_policy"):
        PortfolioOverlay(overlap_policy="bogus")
    with pytest.raises(ValueError, match="cash_sweep_symbol"):
        PortfolioOverlay(cash_sweep_symbol=True)  # type: ignore[arg-type]

    # load_factor_manifest rejects boolean values in optional numeric fields
    with pytest.raises(ValueError, match="must not be bool"):
        load_factor_manifest(
            {
                "schema_version": "factor_manifest/1.0",
                "factors": {
                    "f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 5, "gate6_pass": True, "icir": True}
                },
            }
        )
    with pytest.raises(ValueError, match="must not be bool"):
        load_factor_manifest(
            {
                "schema_version": "factor_manifest/1.0",
                "factors": {
                    "f1": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 5, "gate6_pass": True, "eval_window_days": False}
                },
            }
        )
