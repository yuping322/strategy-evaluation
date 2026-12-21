"""Tests for zero-bar-overlap VWAP replay, qdata auto-limit derivation, passport tampering & CLI E2E."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from strategy_evaluation.cli import main as cli_main
from strategy_evaluation.data.qdata_lake import load_qdata_market_panel
from strategy_evaluation.execution.replay import ReplayConfig, run_strategy_replay
from strategy_evaluation.gates.runner import evaluate_strategy
from strategy_evaluation.passport.schema import (
    verify_portfolio_passport,
    verify_strategy_passport,
)
from tests.conftest import golden_pass_builder


def test_replay_zero_bar_overlap_vwap_prevents_overnight_lookahead() -> None:
    """Signal at T close executing at T+1 VWAP must NOT capture T->T+1 VWAP jump."""
    dates = pd.bdate_range("2024-01-02", periods=6)
    # Stock A jumps +10% on Day 1 (T+1), then stays completely flat on Days 2..5
    rows = []
    px_a = [10.0, 11.0, 11.0, 11.0, 11.0, 11.0]
    px_b = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    for i, d in enumerate(dates):
        rows.append({"date": d, "symbol": "000001.SZ", "open": px_a[i], "close": px_a[i], "vwap": px_a[i]})
        rows.append({"date": d, "symbol": "000002.SZ", "open": px_b[i], "close": px_b[i], "vwap": px_b[i]})
    md = pd.DataFrame(rows)

    # Sneaky signal enters Stock A at Day 0 close (trying to catch Day 1's +10% jump at Day 1 VWAP)
    weights = pd.DataFrame([{"date": d, "symbol": "000001.SZ", "weight": 1.0} for d in dates])
    res = run_strategy_replay(
        weights,
        md,
        ReplayConfig(commission_rate=0.0, stamp_duty_rate=0.0, slippage_bps=0.0),
    )
    # Because entry occurs AT Day 1 VWAP (11.0), gross return on Days 1..5 must be 0.0!
    assert float(res.daily_returns_1x.sum()) == pytest.approx(0.0, abs=1e-12)
    assert float(res.daily_returns_next_open.sum()) == pytest.approx(0.0, abs=1e-12)


def test_qdata_auto_derives_board_aware_suspension_and_limit_flags(tmp_path: Path) -> None:
    daily_dir = tmp_path / "market_data" / "stock_daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            # Day 1 baseline
            {"trade_date": "20240102", "ts_code": "sz.000001", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "pre_close": 10.0, "volume": 1000, "amount": 50_000_000.0},
            {"trade_date": "20240102", "ts_code": "sh.688001", "open": 20.0, "high": 20.5, "low": 19.5, "close": 20.0, "pre_close": 20.0, "volume": 1000, "amount": 50_000_000.0},
            # Day 2: Mainboard 000001.SZ one-line +10% limit-up; STAR 688001.SH +10% one-line is NOT limit-up (STAR is 20%), and 0 volume = suspended
            {"trade_date": "20240103", "ts_code": "sz.000001", "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0, "pre_close": 10.0, "volume": 500, "amount": 40_000_000.0},
            {"trade_date": "20240103", "ts_code": "sh.688001", "open": 22.0, "high": 22.0, "low": 22.0, "close": 22.0, "pre_close": 20.0, "volume": 0, "amount": 0.0},
            # Day 3: STAR 688001.SH one-line -20% limit-down
            {"trade_date": "20240104", "ts_code": "sz.000001", "open": 11.0, "high": 11.1, "low": 10.9, "close": 11.0, "pre_close": 11.0, "volume": 1000, "amount": 50_000_000.0},
            {"trade_date": "20240104", "ts_code": "sh.688001", "open": 17.6, "high": 17.6, "low": 17.6, "close": 17.6, "pre_close": 22.0, "volume": 100, "amount": 10_000_000.0},
        ]
    )
    df.to_parquet(daily_dir / "2024.parquet", compression="zstd", index=False)

    panel = load_qdata_market_panel(tmp_path)
    day2_main = panel[(panel["date"] == "2024-01-03") & (panel["symbol"] == "000001.SZ")].iloc[0]
    day2_star = panel[(panel["date"] == "2024-01-03") & (panel["symbol"] == "688001.SH")].iloc[0]
    day3_star = panel[(panel["date"] == "2024-01-04") & (panel["symbol"] == "688001.SH")].iloc[0]

    assert bool(day2_main["is_limit_up"]) is True
    assert bool(day2_main["is_suspended"]) is False
    assert bool(day2_star["is_limit_up"]) is False  # +10% is not STAR 20% limit
    assert bool(day2_star["is_suspended"]) is True
    assert bool(day3_star["is_limit_down"]) is True


def test_passport_tamper_expiry_and_cli_verify_e2e(
    tmp_path: Path, golden_card, market_data, factor_manifest, reference_bundle
) -> None:
    out_dir = tmp_path / "passports"
    ledger = tmp_path / "ledger.jsonl"

    pp = evaluate_strategy(
        card=golden_card,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=out_dir,
        ledger_path=ledger,
    )
    assert pp.verdict == "PASS"
    pp_path = out_dir / f"{golden_card.strategy_id}_passport.json"

    # 1. Valid passport passes CLI verify-passport with rc=0
    assert cli_main(["verify-passport", "--passport", str(pp_path)]) == 0

    # 2. Expired passport fails verification
    future = datetime.now(timezone.utc) + timedelta(days=120)
    res_exp = verify_strategy_passport(pp_path, now=future)
    assert not res_exp.valid
    assert any("expired" in e for e in res_exp.errors)

    # 3. Tampering with a single weight in weights/*.parquet triggers WEIGHTS_TAMPERED
    preset0 = pp.approved_presets[0]
    w_file = out_dir / pp.preset_results[preset0]["weights_path"]
    w_df = pd.read_parquet(w_file)
    w_df.iloc[0, w_df.columns.get_loc("weight")] = float(w_df.iloc[0]["weight"]) + 0.001
    w_df.to_parquet(w_file, index=False)

    res_tamper = verify_strategy_passport(pp_path)
    assert not res_tamper.valid
    assert any("WEIGHTS_TAMPERED" in e for e in res_tamper.errors)
    assert cli_main(["verify-passport", "--passport", str(pp_path)]) == 2

    # 4. Portfolio passport expiry & invalid schema checks
    port_pp = tmp_path / "bad_portfolio_passport.json"
    port_pp.write_text(
        json.dumps(
            {
                "schema_version": "wrong/0.0",
                "verdict": "REJECT",
                "sleeves": [],
                "expires_at": "2020-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    port_res = verify_portfolio_passport(port_pp)
    assert not port_res.valid
    assert len(port_res.errors) >= 3
