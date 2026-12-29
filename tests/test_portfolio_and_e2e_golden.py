"""End-to-end golden tests for check, weights tamper detection, portfolio netting & CLI."""

from __future__ import annotations

import json

import pandas as pd

from strategy_evaluation.cli import main as cli_main
from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.contracts.protocol import StrategyContext
from strategy_evaluation.gates.portfolio_runner import evaluate_portfolio
from strategy_evaluation.gates.runner import evaluate_strategy
from strategy_evaluation.passport.schema import (
    verify_portfolio_passport,
    verify_strategy_passport,
)
from tests.conftest import golden_pass_builder, golden_reject_builder


def test_e2e_golden_pass_and_tamper_detection(
    tmp_path, golden_card, market_data, factor_manifest, reference_bundle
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
    assert pp.history_start == market_data["date"].min().date().isoformat()
    assert pp.to_dict()["history_start"] == pp.history_start
    assert "compact_10" in pp.approved_presets
    assert pp.trial_count == 2

    pp_path = out_dir / f"{golden_card.strategy_id}_passport.json"
    ver = verify_strategy_passport(pp_path, verify_weights=True)
    assert ver.valid
    invalid = tmp_path / "invalid_history.json"
    invalid.write_text(json.dumps({**pp.to_dict(), "history_start": "2024-02-31"}))
    check = verify_strategy_passport(invalid, verify_weights=False)
    assert any("history_start" in error for error in check.errors)

    # Tamper with cached weights parquet -> verification MUST fail
    w_file = out_dir / "weights" / f"{golden_card.strategy_id}__compact_10.parquet"
    tampered = pd.read_parquet(w_file)
    tampered.loc[0, "weight"] = 0.012345
    tampered.to_parquet(w_file, index=False)
    ver_bad = verify_strategy_passport(pp_path, verify_weights=True)
    assert not ver_bad.valid
    assert any("WEIGHTS_TAMPERED" in e for e in ver_bad.errors)


def test_signals_mode_capped_at_preliminary(
    tmp_path, golden_card, market_data, factor_manifest, reference_bundle
) -> None:
    sig_df = golden_pass_builder(
        StrategyContext(market_data, None, dict(golden_card.presets[0].params), golden_card, 0)
    )
    pp = evaluate_strategy(
        card=golden_card,
        market_data=market_data,
        mode="signals",
        signals_df=sig_df,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=tmp_path / "sig_out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "PRELIMINARY"
    # PRELIMINARY passport MUST NOT pass live admission verification
    ver = verify_strategy_passport(tmp_path / "sig_out" / f"{golden_card.strategy_id}_passport.json")
    assert not ver.valid


def test_e2e_golden_reject(tmp_path, golden_card, market_data, factor_manifest, reference_bundle) -> None:
    pp = evaluate_strategy(
        card=golden_card,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_reject_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=tmp_path / "rej_out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert pp.verdict == "REJECT"
    assert pp.approved_presets == ()


def test_e2e_portfolio_netting_and_preset_whitelist(
    tmp_path, golden_card, market_data, factor_manifest, reference_bundle
) -> None:
    p_dir = tmp_path / "passports"
    ledger = tmp_path / "ledger.jsonl"

    # Strategy A
    pp_a = evaluate_strategy(
        card=golden_card,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=p_dir,
        ledger_path=ledger,
    )
    assert pp_a.verdict == "PASS"

    # Strategy B (second orthogonal sleeve)
    card_b = load_strategy_card(
        {
            "strategy_id": "golden_beta_v1",
            "family_id": "golden_beta",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.50,
            "max_single_stock_weight": 0.10,
            "max_industry_weight": 0.40,
            "signal_origin": "non_factor",
            "presets": {
                "std_10": {
                    "tranche_divisor": 1,
                    "params": {"top_k": 10, "rebal_every": 15, "signal_col": "alpha_signal_b"},
                }
            },
        }
    )
    pp_b = evaluate_strategy(
        card=card_b,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        factor_manifest=factor_manifest,
        reference_bundle=reference_bundle,
        output_dir=p_dir,
        ledger_path=ledger,
    )
    assert pp_b.verdict == "PASS"

    # 1. Valid portfolio using whitelisted presets
    port_out = tmp_path / "port_out"
    port_pp = evaluate_portfolio(
        profile_source={
            "portfolio_id": "combo_v1",
            "overlay": {
                "max_single_stock_weight": 0.08,
                "max_industry_weight": 0.40,
                "overlap_policy": "weighted_sum",
            },
            "sleeves": [
                {"strategy_id": "golden_alpha_v1", "preset": "compact_10", "weight": 0.25},
                {"strategy_id": "golden_beta_v1", "preset": "std_10", "weight": 0.50},
            ],
        },
        passports_dir=p_dir,
        market_data=market_data,
        reference_bundle=reference_bundle,
        output_dir=port_out,
        ledger_path=ledger,
    )
    assert port_pp.verdict == "PASS"
    assert (port_out / "combo_v1_locked.yaml").exists()
    assert verify_portfolio_passport(port_out / "combo_v1_passport.json").valid

    # 2. Requesting a non-whitelisted preset MUST be rejected
    bad_port = evaluate_portfolio(
        profile_source={
            "portfolio_id": "combo_bad",
            "sleeves": [
                {"strategy_id": "golden_alpha_v1", "preset": "unapproved_magic_7", "weight": 0.50},
                {"strategy_id": "golden_beta_v1", "preset": "std_10", "weight": 0.50},
            ],
        },
        passports_dir=p_dir,
        market_data=market_data,
        reference_bundle=reference_bundle,
        output_dir=tmp_path / "bad_port",
        ledger_path=ledger,
    )
    assert bad_port.verdict == "REJECT"
    assert any("PRESET_NOT_WHITELISTED" in r for r in bad_port.reasons)

    # 3. CLI verify-passport smoke test
    rc = cli_main(["verify-passport", "--passport", str(port_out / "combo_v1_passport.json"), "--kind", "portfolio"])
    assert rc == 0
