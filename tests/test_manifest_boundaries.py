"""Identical input cases for independent manifest producer and consumer checks."""

import pytest

from strategy_evaluation.contracts.factor_manifest import load_factor_manifest


def manifest():
    return {
        "schema_version": "factor_manifest/1.1",
        "factor_compute_commit": "abcde12",
        "factor_evaluation_commit": "bcdef12",
        "generated_at": "2026-12-27T00:00:00Z",
        "factors": {
            "f": {
                "route": "MAIN_POOL",
                "direction": 1,
                "best_horizon": 5,
                "gate6_pass": True,
            },
        },
    }


def reject(raw):
    with pytest.raises((TypeError, ValueError)):
        load_factor_manifest(raw)


@pytest.mark.parametrize("field", ["route", "direction", "best_horizon", "gate6_pass"])
def test_missing_required_fields(field):
    raw = manifest()
    del raw["factors"]["f"][field]
    reject(raw)


@pytest.mark.parametrize("targets", [None, [], "BULL", [" "], ["BULL", None]])
def test_conditional_needs_explicit_targets(targets):
    raw = manifest()
    entry = raw["factors"]["f"]
    entry["route"] = "CONDITIONAL_REGIME"
    if targets is not None:
        entry["target_regimes"] = targets
    reject(raw)


def test_valid_conditional_keeps_targets():
    raw = manifest()
    raw["factors"]["f"].update(route="CONDITIONAL_REGIME", target_regimes=["BULL"])
    assert load_factor_manifest(raw).factors["f"].target_regimes == ("BULL",)
