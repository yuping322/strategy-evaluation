"""Tests for strategy-evaluation <-> FPE contract bridge and FPE PortfolioRelease offline auditing."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from strategy_evaluation.bridge.fpe_export import export_passports_for_fpe
from strategy_evaluation.contracts.card import load_strategy_card
from strategy_evaluation.gates.portfolio_runner import (
    evaluate_portfolio,
    load_fpe_release_as_profile,
)
from strategy_evaluation.gates.runner import evaluate_strategy
from tests.conftest import golden_pass_builder


def _make_card(strategy_id: str, family_id: str, qualified_functions: list[str]) -> dict:
    return {
        "strategy_id": strategy_id,
        "family_id": family_id,
        "version": "1.2.0",
        "track": "low_freq",
        "rebalance_type": "periodic",
        "execution_timing": "t_close_to_t1_vwap",
        "required_data_feeds": ["daily_ohlcv"],
        "max_portfolio_weight": 0.60,
        "max_single_stock_weight": 0.15,
        "max_industry_weight": 0.40,
        "signal_origin": "non_factor",
        "qualified_functions": qualified_functions,
        "implementation_form": "STANDALONE",
        "max_gross_capacity_cny": 50_000_000.0,
        "style_groups": ["quality_value"],
        "approved_horizons": ["5D", "20D"],
        "presets": [
            {"name": "std_20", "tranche_divisor": 1, "params": {"top_k": 10}},
        ],
    }


def _builder_top_mom(ctx):
    md = ctx.market_data.copy()
    dates = sorted(md["date"].unique())
    rows = []
    for i, d in enumerate(dates):
        if i % 20 != 0:
            continue
        day = md[md["date"] == d].sort_values("symbol")
        syms = day["symbol"].tolist()[:10]
        w = 1.0 / len(syms)
        for s in syms:
            rows.append({"date": d, "symbol": s, "weight": w})
    return pd.DataFrame(rows)


def test_card_metadata_and_returns_persistence_and_fpe_export(
    market_data, tmp_path: Path
):
    card_a = load_strategy_card(_make_card("strat_alpha_a", "fam_a", ["RETURN", "PROTECTION"]))
    card_b = load_strategy_card(_make_card("strat_alpha_b", "fam_b", ["RETURN", "DIVERSIFICATION"]))
    assert card_a.validate() == []
    assert card_a.qualified_functions == ("RETURN", "PROTECTION")
    assert card_a.max_gross_capacity_cny == 50_000_000.0

    passports_dir = tmp_path / "passports"
    ledger = tmp_path / "ledger.jsonl"

    pp_a = evaluate_strategy(
        card=card_a,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        ortho_scope="standalone_new_track",
        output_dir=passports_dir,
        ledger_path=ledger,
    )
    pp_b = evaluate_strategy(
        card=card_b,
        market_data=market_data,
        mode="entrypoint",
        builder=golden_pass_builder,
        ortho_scope="standalone_new_track",
        output_dir=passports_dir,
        ledger_path=ledger,
    )
    assert pp_a.verdict == "PASS"
    assert pp_b.verdict == "PASS"

    # Verify standalone returns persisted alongside weights
    info_a = pp_a.preset_results["std_20"]
    assert info_a["returns_path"] == "returns/strat_alpha_a__std_20.parquet"
    assert info_a["returns_sha256"]
    assert (passports_dir / info_a["returns_path"]).exists()

    # Export to FPE contract bundle
    fpe_out = tmp_path / "fpe_inputs"
    bundle = export_passports_for_fpe(
        passports_dir=passports_dir,
        output_dir=fpe_out,
        approval_state="PAPER",
    )
    assert set(bundle.exported_strategies) == {"strat_alpha_a", "strat_alpha_b"}
    assert bundle.role_evidence_path.exists()
    assert bundle.strategy_release_path.exists()
    assert bundle.base_profile_path.exists()
    assert (bundle.run_bundle_dir / "runtime_specs.json").exists()
    assert (bundle.run_bundle_dir / "standalone_strategy_daily_pnl.parquet").exists()

    # Validate role_evidence_set/1.0 structure
    role_doc = yaml.safe_load(bundle.role_evidence_path.read_text(encoding="utf-8"))
    assert role_doc["schema_version"] == "role_evidence_set/1.0"
    assert len(role_doc["strategies"]) == 2
    assert role_doc["strategies"][0]["eligibility_state"] == "ELIGIBLE"

    # Validate strategy_release/2.0 structure (must default to PAPER, never auto-ACTIVE)
    rel_doc = yaml.safe_load(bundle.strategy_release_path.read_text(encoding="utf-8"))
    assert rel_doc["schema_version"] == "strategy_release/2.0"
    for r in rel_doc["releases"]:
        assert r["approval_state"] == "PAPER"
        assert r["expires_at"]
        assert r["approved_presets"] == ["std_20"]
        assert r["weights_sha256"]

    # Fail-closed when passport TTL is expired
    future_now = datetime.now(timezone.utc) + timedelta(days=120)
    with pytest.raises(ValueError, match="expired"):
        export_passports_for_fpe(
            passports_dir=passports_dir,
            output_dir=tmp_path / "fpe_expired",
            known_at=future_now,
            fail_on_invalid=True,
        )

    # Audit a mock FPE STRATEGY_BUDGET portfolio_release.json directly via evaluate_portfolio
    fpe_release = {
        "portfolio_release_id": "fpe_rel_20261222_001",
        "decision_level": "STRATEGY_BUDGET",
        "allocations": [
            {"strategy_id": "strat_alpha_a", "allocation": 0.55, "selected": True},
            {"strategy_id": "strat_alpha_b", "allocation": 0.45, "selected": True},
        ],
    }
    rel_path = tmp_path / "portfolio_release.json"
    rel_path.write_text(json.dumps(fpe_release), encoding="utf-8")

    prof = load_fpe_release_as_profile(rel_path, passports_dir=passports_dir)
    assert prof["portfolio_id"] == "fpe_rel_20261222_001"
    assert len(prof["sleeves"]) == 2

    port_pp = evaluate_portfolio(
        fpe_release_path=rel_path,
        passports_dir=passports_dir,
        market_data=market_data,
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "port_audit",
        ledger_path=ledger,
    )
    assert port_pp.verdict == "PASS"
    assert port_pp.portfolio_id == "fpe_rel_20261222_001"
