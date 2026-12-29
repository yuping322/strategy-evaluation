"""Hardened contract tests for factor_manifest/1.0 -> strategy-evaluation Gate 1."""

from __future__ import annotations

import pytest

from strategy_evaluation.contracts.card import FactorDependency, PresetSpec, StrategyCard
from strategy_evaluation.contracts.factor_manifest import (
    compute_manifest_sha256,
    load_factor_manifest,
    validate_card_against_manifest,
)


def _make_card(deps: tuple[FactorDependency, ...]) -> StrategyCard:
    return StrategyCard(
        strategy_id="test_strat",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("daily_ohlcv",),
        max_portfolio_weight=1.0,
        signal_origin="factor",
        factor_deps=deps,
        presets=(PresetSpec(name="default", tranche_divisor=1),),
        family_id="equity_factor",
        hold_days=20,
    )


def _signed_manifest(factors: dict) -> dict:
    raw = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": "e3bf063",
        "factor_evaluation_commit": "e596e1a",
        "generated_at": "2026-12-22T00:00:00+00:00",
        "factors": factors,
    }
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    return raw


def test_gate_only_with_gate6_false_passes_as_gate_and_blocks_as_primary() -> None:
    manifest = load_factor_manifest(
        _signed_manifest(
            {
                "f_main": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True},
                "f_gate": {"route": "GATE_ONLY", "direction": -1, "best_horizon": 20, "gate6_pass": False},
            }
        )
    )
    ok_card = _make_card((FactorDependency("f_main", "primary"), FactorDependency("f_gate", "gate")))
    res_ok = validate_card_against_manifest(ok_card, manifest)
    assert res_ok.passed, res_ok.reasons

    bad_card = _make_card((FactorDependency("f_gate", "primary"),))
    res_bad = validate_card_against_manifest(bad_card, manifest)
    assert not res_bad.passed
    assert any("GATE_ONLY" in r for r in res_bad.reasons)


def test_entry_overlay_and_regime_scoped_routes() -> None:
    manifest = load_factor_manifest(
        _signed_manifest(
            {
                "f_ovl": {"route": "ENTRY_OVERLAY", "direction": 1, "best_horizon": 5, "gate6_pass": True},
                "f_reg": {
                    "route": "REGIME_SCOPED",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                    "valid_regime": "bear_2022_2024",
                    "eval_window_days": 380,
                },
            }
        )
    )
    ok_card = _make_card(
        (FactorDependency("f_reg", "primary"), FactorDependency("f_ovl", "overlay"))
    )
    assert ok_card.validate() == []
    res = validate_card_against_manifest(ok_card, manifest)
    assert not res.passed
    assert any("REGIME_SCOPED" in reason for reason in res.reasons)

    bad_ovl_primary = _make_card((FactorDependency("f_ovl", "primary"),))
    res_bad = validate_card_against_manifest(bad_ovl_primary, manifest)
    assert not res_bad.passed
    assert any("ENTRY_OVERLAY" in r for r in res_bad.reasons)


def test_fail_closed_manifest_validation_and_tamper_detection() -> None:
    raw = _signed_manifest(
        {"f_main": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}}
    )
    # Tamper direction without updating manifest_sha256
    tampered = dict(raw)
    tampered["factors"] = {"f_main": {"route": "MAIN_POOL", "direction": -1, "best_horizon": 20, "gate6_pass": True}}
    with pytest.raises(ValueError, match="tamper"):
        load_factor_manifest(tampered)

    # Unsupported schema_version
    with pytest.raises(ValueError, match="schema_version"):
        load_factor_manifest({"schema_version": "factor_manifest/9.9", "factors": {}})

    # Missing route (no fail-open default)
    with pytest.raises(ValueError, match="route"):
        load_factor_manifest(
            {"schema_version": "factor_manifest/1.0", "factors": {"x": {"direction": 1, "best_horizon": 20}}}
        )

    # Invalid direction (bool or 0)
    with pytest.raises(ValueError, match="direction"):
        load_factor_manifest(
            {"schema_version": "factor_manifest/1.0", "factors": {"x": {"route": "MAIN_POOL", "direction": True, "best_horizon": 20}}}
        )
