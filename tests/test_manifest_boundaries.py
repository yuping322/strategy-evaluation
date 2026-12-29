"""Identical input cases for independent manifest producer and consumer checks."""

import pytest

from strategy_evaluation.contracts.factor_manifest import (
    compute_manifest_sha256,
    load_factor_manifest,
)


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
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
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
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    assert load_factor_manifest(raw).factors["f"].target_regimes == ("BULL",)


def test_require_digest_and_explicit_legacy_mode():
    raw = manifest()
    with pytest.raises(ValueError, match="manifest_sha256"):
        load_factor_manifest(raw)
    assert load_factor_manifest(raw, require_sha256=False)
    with pytest.raises(TypeError, match="require_sha256"):
        load_factor_manifest(raw, require_sha256=0)


@pytest.mark.parametrize("days", [0, -1, False, 1.5, "3", None])
def test_invalid_eval_window(days):
    raw = manifest()
    raw["factors"]["f"]["eval_window_days"] = days
    reject(raw)


def test_scoped_requires_nonblank_sample_label():
    raw = manifest()
    raw["factors"]["f"].update(route="REGIME_SCOPED")
    reject(raw)
    raw["factors"]["f"]["valid_regime"] = " "
    reject(raw)


def test_primary_requires_evaluation_commit_and_live_route():
    from strategy_evaluation.contracts.card import load_strategy_card
    from strategy_evaluation.contracts.factor_manifest import validate_card_against_manifest

    card = load_strategy_card({
        "strategy_id": "sample", "required_data_feeds": ["fulla_daily"],
        "factor_deps": [{"factor_id": "f", "usage": "primary"}],
        "presets": {"std": {"tranche_divisor": 1, "params": {}}},
    })
    for commit, route, expected in [
        ("bcdef12", "MAIN_POOL", True),
        (" ", "MAIN_POOL", False),
        ("bcdef12", "REGIME_SCOPED", False),
    ]:
        raw = manifest()
        raw["factor_evaluation_commit"] = commit
        raw["factors"]["f"].update(route=route, valid_regime="bear_2024")
        raw["manifest_sha256"] = compute_manifest_sha256(raw)
        if not commit.strip():
            with pytest.raises(ValueError, match="factor_evaluation_commit"):
                load_factor_manifest(raw)
            continue
        assert validate_card_against_manifest(card, load_factor_manifest(raw)).passed is expected
