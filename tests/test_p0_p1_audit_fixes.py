"""Regression tests for all 4 P0 + 2 P1 audit fixes (v0.3.2 -> v0.3.3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.contracts.protocol import (
    validate_target_weights_frame,
)
from strategy_evaluation.data.qdata_lake import (
    QDataLakeError,
    load_qdata_benchmark_returns,
    load_qdata_market_panel,
)
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    _apply_a_share_execution_locks,
    prepare_market_panel,
    run_strategy_replay,
)
from strategy_evaluation.gates.runner import evaluate_strategy


def _make_synthetic_market(n_days: int = 40, n_stocks: int = 4) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    syms = [f"00000{i}.SZ" for i in range(1, n_stocks + 1)]
    rows = []
    for s_idx, sym in enumerate(syms):
        px = 10.0 + s_idx
        for d_idx, dt in enumerate(dates):
            px = px * (1.0 + 0.002 * (s_idx + 1))
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "vwap": px,
                    "raw_close": px,
                    "adv20": 80_000_000.0,
                    "industry": f"IND_{s_idx % 2}",
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                }
            )
    return pd.DataFrame(rows)


def test_p0_1_saa_nested_card_schema_parsing() -> None:
    saa_card_dict = {
        "schema_version": "strategy_card/1.1",
        "strategy_id": "l3a_div_roe_trend_buf_v1",
        "version": "v1",
        "display_name": "L3a Red-Chip ROE Trend",
        "signal_definition": {
            "beta": "csi500_csi1000",
            "hold_days": 30,
            "rebalance": "staggered_10d_3tranche",
        },
        "parameters": {"n_tranches": 3, "hold_days": 30},
        "execution": {"entry_model": "next_vwap"},
        "data": {
            "sources": [
                {"logical_name": "stock_daily", "known_at": "T_close"},
                {"logical_name": "daily_basic", "known_at": "T_after_close"},
                {"logical_name": "universe_csi500_pit", "known_at": "T_after_close"},
            ]
        },
        "evidence": {"experiment_family": "l3a_div_roe_trend_research"},
        "risk_budget": {
            "max_portfolio_weight": 0.30,
            "max_single_name_weight": 0.08,
            "max_industry_weight": 0.25,
        },
    }
    card = load_strategy_card(saa_card_dict)
    assert card.validate() == []
    assert card.required_data_feeds == ("stock_daily", "daily_basic", "universe_csi500_pit")
    assert card.max_portfolio_weight == pytest.approx(0.30)
    assert card.max_single_stock_weight == pytest.approx(0.08)
    assert card.max_industry_weight == pytest.approx(0.25)
    assert card.execution_timing == "t_close_to_t1_vwap"
    assert card.track == "low_freq"
    assert card.hold_days == 30
    assert card.presets[0].tranche_divisor == 3
    assert card.family_id == "l3a_div_roe_trend_research"
    assert card.benchmark == "000905.SH"


def test_p0_2_qdata_lake_loads_meta_stock_info_and_benchmark(tmp_path: Path) -> None:
    md_dir = tmp_path / "market_data"
    (md_dir / "daily" / "stock_daily").mkdir(parents=True)
    (md_dir / "daily" / "index_daily").mkdir(parents=True)
    (md_dir / "meta").mkdir(parents=True)

    dates = pd.bdate_range("2025-01-02", periods=5)
    sd = pd.DataFrame(
        {
            "symbol": ["000001.SZ"] * 5,
            "date": dates,
            "open": [10.0, 10.2, 10.1, 10.5, 10.8],
            "high": [10.3, 10.4, 10.3, 10.6, 10.9],
            "low": [9.9, 10.0, 10.0, 10.3, 10.6],
            "close": [10.1, 10.3, 10.2, 10.5, 10.8],
            "volume": [1_000_000.0] * 5,
            "amount": [10_200_000.0] * 5,
        }
    )
    sd.to_parquet(md_dir / "daily" / "stock_daily" / "2025_01.parquet", index=False)

    # Specifically write meta/stock_info.parquet (not stock_basic)
    info = pd.DataFrame({"symbol": ["000001.SZ"], "industry": ["银行"]})
    info.to_parquet(md_dir / "meta" / "stock_info.parquet", index=False)

    ix = pd.DataFrame(
        {
            "index_code": ["000300.SH"] * 5,
            "date": dates,
            "close": [4000.0, 4040.0, 4020.0, 4100.0, 4141.0],
        }
    )
    ix.to_parquet(md_dir / "daily" / "index_daily" / "2025.parquet", index=False)

    panel = load_qdata_market_panel(tmp_path, require_industry=True)
    assert (panel["industry"] == "银行").all()

    bench = load_qdata_benchmark_returns(tmp_path, "CSI300")
    assert bench.name == "000300.SH"
    assert len(bench) == 5
    assert bench.iloc[1] == pytest.approx(0.01, rel=1e-6)

    # Verify require_industry raises when industry file is absent
    (md_dir / "meta" / "stock_info.parquet").unlink()
    with pytest.raises(QDataLakeError):
        load_qdata_market_panel(tmp_path, require_industry=True)


def test_p0_3_dynamic_benchmark_replaces_hardcoded_ew() -> None:
    md = _make_synthetic_market(n_days=30, n_stocks=4)
    dates = sorted(md["date"].unique())
    w_df = pd.DataFrame(
        [{"date": d, "symbol": "000001.SZ", "weight": 0.5} for d in dates]
    )
    custom_bench = pd.Series(0.0, index=pd.DatetimeIndex(dates), name="000300.SH")

    res_ew = run_strategy_replay(w_df, md)
    res_csi = run_strategy_replay(
        w_df,
        md,
        ReplayConfig(benchmark_returns=custom_bench, benchmark_name="CSI300"),
    )
    assert res_ew.benchmark_name == "EW_FullA"
    assert res_csi.benchmark_name == "CSI300"
    assert (res_csi.benchmark_returns == 0.0).all()
    assert res_csi.excess_cagr_2x > res_ew.excess_cagr_2x


def test_p0_4_saa_signal_board_schema_and_prefix_symbol_bridge() -> None:
    md = _make_synthetic_market(n_days=20, n_stocks=2)
    dates = sorted(md["date"].unique())
    # SAA signal_board/1.1 columns + prefix symbol format
    saa_sig = pd.DataFrame(
        [
            {"signal_date": d, "stock_code": "sz.000001", "target_weight": 0.5}
            for d in dates[:10]
        ]
    )
    norm, errs = validate_target_weights_frame(saa_sig)
    assert errs == []
    assert list(norm["symbol"].unique()) == ["000001.SZ"]

    rep = run_strategy_replay(saa_sig, md)
    assert (rep.daily_returns_1x.abs() > 1e-8).sum() >= 8


def test_p1_1_periodic_hold_days_carry_forward_eliminates_cash_collapse() -> None:
    md = _make_synthetic_market(n_days=40, n_stocks=2)
    dates = sorted(md["date"].unique())
    # Rebalance only every 10 trading days (4 signal dates total)
    sparse_sig = pd.DataFrame(
        [
            {"date": dates[i], "symbol": "000002.SZ", "weight": 1.0}
            for i in (0, 10, 20, 30)
        ]
    )
    rep_raw = run_strategy_replay(sparse_sig, md, ReplayConfig(hold_days=1))
    rep_held = run_strategy_replay(sparse_sig, md, ReplayConfig(hold_days=10))

    assert (rep_raw.daily_returns_2x.abs() > 1e-8).sum() < 10
    assert (rep_held.daily_returns_2x.abs() > 1e-8).sum() >= 35
    assert rep_held.cagr_1x > rep_raw.cagr_1x
    assert rep_held.ann_turnover_1way < rep_raw.ann_turnover_1way


def test_p1_2_sell_locked_preserves_locked_weight_and_prepared_panel_parity(tmp_path: Path) -> None:
    # Part A: sell_locked must NOT be scaled down when gross > 1.0
    dates = pd.bdate_range("2025-01-02", periods=2)
    desired = pd.DataFrame(
        [[0.6, 0.4, 0.0], [0.0, 0.4, 0.6]],
        index=dates,
        columns=["A", "B", "C"],
    )
    ldn = pd.DataFrame(
        [[False, False, False], [True, False, False]],
        index=dates,
        columns=["A", "B", "C"],
    )
    actual, blocked, locked, buy_attempts, sell_attempts = _apply_a_share_execution_locks(desired, None, None, ldn)
    assert buy_attempts >= 1
    assert sell_attempts >= 1
    assert locked == 1
    assert blocked == 0
    # Stock A was sell_locked at 0.6 -> MUST remain 0.6, while B & C share remaining 0.4 budget!
    assert actual.iloc[1]["A"] == pytest.approx(0.6, abs=1e-9)
    assert actual.iloc[1].sum() == pytest.approx(1.0, abs=1e-9)
    assert actual.iloc[1]["B"] == pytest.approx(0.16, abs=1e-9)
    assert actual.iloc[1]["C"] == pytest.approx(0.24, abs=1e-9)

    # Part B: PreparedMarketPanel produces bit-for-bit identical replay & works in evaluate_strategy
    md = _make_synthetic_market(n_days=25, n_stocks=3)
    w_df = pd.DataFrame(
        [{"date": d, "symbol": "000001.SZ", "weight": 0.5} for d in sorted(md["date"].unique())]
    )
    panel = prepare_market_panel(md)
    r_df = run_strategy_replay(w_df, md)
    r_pp = run_strategy_replay(w_df, panel)
    assert r_df.cagr_1x == pytest.approx(r_pp.cagr_1x, abs=1e-12)
    assert r_df.excess_cagr_2x == pytest.approx(r_pp.excess_cagr_2x, abs=1e-12)

    card = load_strategy_card(
        {
            "schema_version": "strategy_card/1.1",
            "strategy_id": "test_panel_reuse",
            "signal_definition": {"hold_days": 5},
            "data": {"sources": [{"logical_name": "stock_daily"}]},
        }
    )
    passport = evaluate_strategy(
        card=card,
        prepared_panel=panel,
        mode="signals",
        signals_df=w_df,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert passport.strategy_id == "test_panel_reuse"
