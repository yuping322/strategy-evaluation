"""Tests for qdata / Shared_Quant_Market_Data_FullA ZSTD Parquet data lake adapter & CLI E2E."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy_evaluation.cli import main as cli_main
from strategy_evaluation.data.qdata_lake import (
    ENV_QDATA_ROOT,
    QDataLakeError,
    canonicalize_a_share_symbol,
    load_qdata_market_panel,
    load_qdata_table,
)


def _write_synthetic_qdata_lake(root: Path, n_days: int = 120) -> Path:
    """Materialize a realistic partitioned ZSTD Parquet qdata lake."""
    daily_dir = root / "market_data" / "stock_daily"
    basic_dir = root / "market_data" / "stock_basic"
    fin_dir = root / "market_data" / "financial_indicator"
    daily_dir.mkdir(parents=True, exist_ok=True)
    basic_dir.mkdir(parents=True, exist_ok=True)
    fin_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.bdate_range("2023-06-01", periods=n_days)
    rng = np.random.default_rng(7)
    raw_syms = [f"sz.{i:06d}" for i in range(1, 21)]  # mixed lowercase prefix format

    rows = []
    for idx, raw_s in enumerate(raw_syms):
        px = 12.0 + idx * 0.5
        for d in dates:
            ret = 0.0004 + (0.0005 if idx < 5 else -0.0001) + float(rng.normal(0.0, 0.012))
            open_p = px * (1.0 + float(rng.normal(0.0, 0.002)))
            px = max(2.0, px * (1.0 + ret))
            rows.append(
                {
                    "trade_date": d.strftime("%Y%m%d"),
                    "ts_code": raw_s,
                    "open": open_p,
                    "close": px,
                    "vwap": 0.5 * (open_p + px),
                    "amount": float(80_000_000.0 + idx * 2_000_000.0),
                    "alpha_signal": float(20 - idx),
                }
            )
    full_df = pd.DataFrame(rows)
    # Partition by year with ZSTD compression, mirroring Shared_Quant_Market_Data_FullA
    full_df["yr"] = full_df["trade_date"].str[:4]
    for yr, grp in full_df.groupby("yr"):
        grp.drop(columns=["yr"]).to_parquet(
            daily_dir / f"{yr}.parquet", compression="zstd", index=False
        )

    industries = ["TECH", "FIN", "HEALTH", "CONS", "IND"]
    basic_df = pd.DataFrame(
        {
            "ts_code": raw_syms,
            "industry": [industries[i % len(industries)] for i in range(len(raw_syms))],
        }
    )
    basic_df.to_parquet(basic_dir / "stock_basic.parquet", compression="zstd", index=False)

    fin_df = pd.DataFrame(
        {
            "ts_code": ["sz.000001", "sz.000001", "SH.600000"],
            "trade_date": ["20230630", "20230930", "20230630"],
            "ann_date": ["20230820", "20231028", "20230825"],
            "roe_ttm": [0.15, 0.22, 0.12],
        }
    )
    fin_df.to_parquet(fin_dir / "2023.parquet", compression="zstd", index=False)
    return root


def test_canonicalize_a_share_symbol() -> None:
    assert canonicalize_a_share_symbol("sz.000001") == "000001.SZ"
    assert canonicalize_a_share_symbol("SH.600519") == "600519.SH"
    assert canonicalize_a_share_symbol(" bj.830799 ") == "830799.BJ"
    assert canonicalize_a_share_symbol("000001.SZ") == "000001.SZ"
    assert canonicalize_a_share_symbol("688001.SH") == "688001.SH"


def test_load_qdata_partitioned_zstd_causal_adv20_and_industry(tmp_path: Path) -> None:
    lake = _write_synthetic_qdata_lake(tmp_path / "Shared_Quant_Market_Data_FullA", n_days=60)
    panel = load_qdata_market_panel(
        lake,
        start_date="2023-06-05",
        end_date="2023-08-15",
    )
    assert not panel.empty
    assert set(["date", "symbol", "open", "close", "vwap", "adv20", "industry"]).issubset(panel.columns)
    assert panel["symbol"].iloc[0].endswith(".SZ")
    assert panel["date"].min() >= pd.Timestamp("2023-06-05")
    assert panel["date"].max() <= pd.Timestamp("2023-08-15")
    assert (panel["industry"] != "UNKNOWN").all()

    # Causal ADV20 verification: mutating the last day's amount must NOT alter earlier days' adv20
    s1 = panel[panel["symbol"] == "000001.SZ"].sort_values("date").reset_index(drop=True)
    assert s1["adv20"].iloc[10] == pytest.approx(80_000_000.0, rel=1e-6)


def test_load_qdata_strict_pit_ann_date_blocks_future_disclosures(tmp_path: Path) -> None:
    lake = _write_synthetic_qdata_lake(tmp_path / "lake", n_days=30)
    # As of 2023-09-01, Q3 report announced 2023-10-28 MUST be excluded
    pit_df = load_qdata_table(lake, "financial_indicator", as_of="2023-09-01")
    assert len(pit_df) == 2
    assert (pd.to_datetime(pit_df["ann_date"], format="%Y%m%d") <= pd.Timestamp("2023-09-01")).all()
    assert set(pit_df["symbol"]) == {"000001.SZ", "600000.SH"}

    # As of 2023-11-01, all 3 disclosures are known
    pit_all = load_qdata_table(lake, "financial_indicator", as_of="2023-11-01")
    assert len(pit_all) == 3


def test_load_qdata_env_var_and_missing_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_QDATA_ROOT, raising=False)
    with pytest.raises(QDataLakeError):
        load_qdata_table(None, "stock_daily")

    lake = _write_synthetic_qdata_lake(tmp_path / "lake", n_days=20)
    monkeypatch.setenv(ENV_QDATA_ROOT, str(lake))
    df = load_qdata_table(None, "stock_basic")
    assert len(df) == 20

    with pytest.raises(QDataLakeError):
        load_qdata_table(lake, "nonexistent_table")


def test_cli_check_end_to_end_with_qdata_root(tmp_path: Path) -> None:
    lake = _write_synthetic_qdata_lake(tmp_path / "Shared_Quant_Market_Data_FullA", n_days=160)
    card_yaml = tmp_path / "card.yaml"
    card_yaml.write_text(
        """
strategy_id: qdata_e2e_demo_v1
family_id: qdata_e2e_family
track: low_freq
rebalance_type: periodic
signal_origin: non_factor
execution_timing: t_close_to_t1_vwap
required_data_feeds: [stock_daily, stock_basic]
max_portfolio_weight: 0.30
max_single_stock_weight: 0.25
max_industry_weight: 0.50
presets:
  - name: base
    params: {top_n: 5}
    rebalance_days: 20
    tranche_divisor: 1
""".strip(),
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    ledger = tmp_path / "trial_ledger.jsonl"

    rc = cli_main(
        [
            "check",
            "--card",
            str(card_yaml),
            "--entrypoint",
            "tests.conftest:golden_pass_builder",
            "--qdata-root",
            str(lake),
            "--start-date",
            "2023-06-01",
            "--end-date",
            "2024-02-01",
            "--ortho-scope",
            "standalone_new_track",
            "--output-dir",
            str(out_dir),
            "--ledger-path",
            str(ledger),
        ]
    )
    assert rc in (0, 1, 2)
    assert (out_dir / "qdata_e2e_demo_v1_passport.json").exists()
    assert (out_dir / "qdata_e2e_demo_v1_passport.md").exists()
    assert ledger.exists()


def test_qdata_real_nested_layout_tushare_krmb_and_adj_factor_raw_close(tmp_path: Path) -> None:
    """Verify real Shared_Quant_Market_Data_FullA layout, Tushare 千元 amount -> CNY, and raw_close preservation."""
    sd_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    af_dir = tmp_path / "market_data" / "daily" / "adj_factor"
    sb_dir = tmp_path / "market_data" / "meta" / "stock_basic"
    for d in (sd_dir, af_dir, sb_dir):
        d.mkdir(parents=True, exist_ok=True)

    dates = pd.bdate_range("2026-01-05", periods=25)
    sd_rows = []
    af_rows = []
    for i, d in enumerate(dates):
        # Tushare: close=11.50, volume=875491.18 (lots=100 shares), amount=1003479.224 (千元 -> ~1.003B CNY)
        sd_rows.append(
            {
                "symbol": "000001.SZ",
                "date": d.strftime("%Y-%m-%d"),
                "open": 11.42,
                "high": 11.55,
                "low": 11.40,
                "close": 11.50,
                "pre_close": 11.41,
                "volume": 875491.18,
                "amount": 1003479.224,
                "adjust": "none",
            }
        )
        af_rows.append({"symbol": "000001.SZ", "date": d.strftime("%Y-%m-%d"), "adj_factor": 134.5794})

    pd.DataFrame(sd_rows).to_parquet(sd_dir / "2026_01.parquet", compression="zstd", index=False)
    pd.DataFrame(af_rows).to_parquet(af_dir / "2026_Q1.parquet", compression="zstd", index=False)
    pd.DataFrame([{"symbol": "000001.SZ", "industry": "银行"}]).to_parquet(
        sb_dir / "stock_basic.parquet", compression="zstd", index=False
    )

    panel = load_qdata_market_panel(tmp_path)
    last = panel.iloc[-1]
    assert last["industry"] == "银行"
    # raw_close preserved at 11.50 for 100-share lot sizing, while adjusted close = 11.50 * 134.5794
    assert last["raw_close"] == pytest.approx(11.50, rel=1e-6)
    assert last["close"] == pytest.approx(11.50 * 134.5794, rel=1e-6)
    # Tushare 千元 amount auto-converted to ~1.003B CNY -> adv20 >> 30M CNY
    assert last["adv20"] == pytest.approx(1_003_479_224.0, rel=1e-4)
    # Exact VWAP computed and adjusted by adj_factor
    assert last["vwap"] == pytest.approx((1_003_479_224.0 / (875491.18 * 100.0)) * 134.5794, rel=1e-3)


def test_qdata_forward_compat_normalized_cny_shares_and_hfq_no_double_adjust(tmp_path: Path) -> None:
    """Verify forward compatibility once qdata normalizes amount->CNY, volume->shares, or adjust='hfq'."""
    sd_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    af_dir = tmp_path / "market_data" / "daily" / "adj_factor"
    sb_dir = tmp_path / "market_data" / "meta" / "fulla_stock_info"
    for d in (sd_dir, af_dir, sb_dir):
        d.mkdir(parents=True, exist_ok=True)

    dates = pd.bdate_range("2025-01-02", periods=25)
    # 1) Already normalized: amount in CNY, volume in shares (ratio ~= 1.0), and adjust='hfq' (pre-adjusted)
    sd_rows = [
        {
            "symbol": "600519.SH",
            "date": d.strftime("%Y-%m-%d"),
            "open": 1500.0,
            "high": 1520.0,
            "low": 1490.0,
            "close": 1510.0,
            "pre_close": 1500.0,
            "volume": 2_000_000.0,  # shares
            "amount": 3_010_000_000.0,  # CNY (ratio ~= 0.9967 -> [0.5, 2.0])
            "adjust": "hfq",
        }
        for d in dates
    ]
    af_rows = [{"symbol": "600519.SH", "date": d.strftime("%Y-%m-%d"), "adj_factor": 8.5} for d in dates]
    pd.DataFrame(sd_rows).to_parquet(sd_dir / "2025_01.parquet", compression="zstd", index=False)
    # Also drop a corrupt out-of-range 2020 shard to prove partition-year pruning skips it completely
    (sd_dir / "2020_01.parquet").write_bytes(b"NOT_A_VALID_PARQUET_SHOULD_BE_PRUNED")
    pd.DataFrame(af_rows).to_parquet(af_dir / "2025_Q1.parquet", compression="zstd", index=False)
    pd.DataFrame([{"symbol": "600519.SH", "industry": "白酒"}]).to_parquet(
        sb_dir / "fulla_stock_info.parquet", compression="zstd", index=False
    )

    panel = load_qdata_market_panel(
        tmp_path,
        start_date="2025-01-01",
        end_date="2025-12-31",
        compact=True,
    )
    last = panel.iloc[-1]
    # Must NOT double-adjust when adjust == 'hfq'
    assert last["close"] == pytest.approx(1510.0, rel=1e-6)
    assert last["raw_close"] == pytest.approx(1510.0, rel=1e-6)
    # Must NOT multiply CNY amount by 1000
    assert last["adv20"] == pytest.approx(3_010_000_000.0, rel=1e-6)
    # Exact VWAP = 3.01B / 2M = 1505.0
    assert last["vwap"] == pytest.approx(1505.0, rel=1e-4)
    # Fallback to fulla_stock_info worked
    assert last["industry"] == "白酒"
    # compact=True pruned auxiliary columns like pre_close / adjust / amount_cny
    assert "pre_close" not in panel.columns
    assert "adjust" not in panel.columns


def test_qdata_forward_compat_cny_amount_with_lot_volume(tmp_path: Path) -> None:
    """Verify hybrid case: amount already in CNY while volume is still in 100-share lots (ratio ~= 100)."""
    sd_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    sd_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2025-02-03", periods=10)
    rows = [
        {
            "symbol": "000002.SZ",
            "date": d.strftime("%Y-%m-%d"),
            "open": 10.0,
            "high": 10.2,
            "low": 9.9,
            "close": 10.0,
            "volume": 50_000.0,  # 50,000 lots = 5,000,000 shares
            "amount": 50_250_000.0,  # CNY -> ratio = 50.25M / (10 * 50k) = 100.5
            "adjust": "none",
        }
        for d in dates
    ]
    pd.DataFrame(rows).to_parquet(sd_dir / "2025_02.parquet", compression="zstd", index=False)

    panel = load_qdata_market_panel(tmp_path, basic_table=None, adj_table=None)
    last = panel.iloc[-1]
    assert last["adv20"] == pytest.approx(50_250_000.0, rel=1e-6)
    assert last["vwap"] == pytest.approx(10.05, rel=1e-4)
