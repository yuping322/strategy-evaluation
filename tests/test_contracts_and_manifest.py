"""Tests for StrategyCard validation, factor manifest rules, and AST-normalized logic hashing."""

from __future__ import annotations

from strategy_evaluation.contracts.card import (
    compute_logic_sha256,
    load_strategy_card,
)
from strategy_evaluation.contracts.factor_manifest import validate_card_against_manifest


def test_presets_hard_cap_max_3() -> None:
    card = load_strategy_card(
        {
            "strategy_id": "too_many_presets",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "non_factor",
            "presets": {
                f"p{i}": {"tranche_divisor": 1, "params": {"top_k": 10 + i}}
                for i in range(4)
            },
        }
    )
    errs = card.validate()
    assert any("too many presets" in e for e in errs)


def test_periodic_requires_tranche_divisor() -> None:
    card = load_strategy_card(
        {
            "strategy_id": "missing_td",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "non_factor",
        }
    )
    errs = card.validate()
    assert any("tranche_divisor" in e for e in errs)


def test_gate_only_factor_blocked_from_primary_usage(factor_manifest) -> None:
    bad_card = load_strategy_card(
        {
            "strategy_id": "misuse_gate_only",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "tranche_divisor": 1,
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "factor",
            "factor_deps": [{"factor_id": "cashflow_crowding_gate", "usage": "primary"}],
        }
    )
    res = validate_card_against_manifest(bad_card, factor_manifest)
    assert not res.passed
    assert any("GATE_ONLY" in r for r in res.reasons)


def test_non_factor_skips_manifest() -> None:
    card = load_strategy_card(
        {
            "strategy_id": "c2_event",
            "track": "event_pulse",
            "rebalance_type": "event",
            "execution_timing": "t1_premarket_0915",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "non_factor",
        }
    )
    assert card.validate() == []
    res = validate_card_against_manifest(card, None)
    assert res.passed


def test_logic_sha256_immune_to_docstrings_and_comments(tmp_path, golden_card) -> None:
    import importlib.util

    def _load_fn(name: str, code: str):
        f = tmp_path / f"{name}.py"
        f.write_text(code, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, f)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.build

    fn_v1 = _load_fn(
        "m1",
        'def build(x):\n    """Original docstring."""\n    # comment A\n    return x + 1\n',
    )
    fn_v2 = _load_fn(
        "m2",
        'def build(x):\n    """Rewritten docstring\n    with extra lines."""\n    # different comment\n\n    return x + 1\n',
    )
    fn_v3 = _load_fn("m3", "def build(x):\n    return x + 2\n")
    assert compute_logic_sha256(fn_v1, golden_card) == compute_logic_sha256(fn_v2, golden_card)
    assert compute_logic_sha256(fn_v1, golden_card) != compute_logic_sha256(fn_v3, golden_card)
