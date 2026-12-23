"""Gate 1: Contract, factor whitelist, production feeds, warmup-safe 5-cutoff causality & 0-seed determinism."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import normalize_date_series
from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
from strategy_evaluation.contracts.factor_manifest import (
    FactorManifest,
    validate_card_against_manifest,
)
from strategy_evaluation.contracts.protocol import (
    StrategyBuilder,
    StrategyContext,
    compute_weights_sha256,
    validate_target_weights_frame,
)


@dataclass(frozen=True)
class Gate1Result:
    passed: bool
    reasons: tuple[str, ...]
    soft_warnings: tuple[str, ...]
    causality_5cutoff_pass: bool | None
    determinism_0seed_pass: bool | None
    manifest_commit: str | None


def _run_5cutoff_causality(
    builder: StrategyBuilder,
    market_data: pd.DataFrame,
    card: StrategyCard,
    preset: PresetSpec,
    full_weights: pd.DataFrame,
) -> tuple[bool, list[str]]:
    if full_weights.empty:
        return False, ["causality check received empty full_weights"]

    # Place 5 cutoffs strictly AFTER first active signal date so rolling warmup windows never false-fail
    active_dates = sorted(normalize_date_series(full_weights["date"]).unique())
    if len(active_dates) < 2:
        return True, []
    if len(active_dates) < 10:
        n_cut = min(5, len(active_dates) - 1)
        cutoff_indices = np.linspace(0, len(active_dates) - 2, n_cut, dtype=int)
    else:
        cutoff_indices = np.linspace(
            max(1, int(len(active_dates) * 0.20)),
            int(len(active_dates) * 0.85),
            5,
            dtype=int,
        )
    cutoffs = sorted({pd.Timestamp(active_dates[i]) for i in cutoff_indices})

    md = market_data.copy()
    md["date"] = normalize_date_series(md["date"])

    for cutoff in cutoffs:
        sliced_md = md[md["date"] <= cutoff].copy()
        ctx = StrategyContext(
            market_data=sliced_md,
            as_of=cutoff,
            preset_params=dict(preset.params),
            card=card,
            seed=0,
        )
        trunc_raw = builder(ctx)
        trunc_w, errs = validate_target_weights_frame(trunc_raw)
        if errs:
            return False, [f"causality cutoff {cutoff.date()} invalid weights: {errs[0]}"]
        if (trunc_w["date"] > cutoff).any():
            return False, [
                f"LOOKAHEAD_FUTURE_DATES: builder emitted dates > cutoff {cutoff.date()}"
            ]

        lhs = full_weights[full_weights["date"] <= cutoff].reset_index(drop=True)
        rhs = trunc_w[trunc_w["date"] <= cutoff].reset_index(drop=True)
        if compute_weights_sha256(lhs) != compute_weights_sha256(rhs):
            return False, [
                f"LOOKAHEAD_LEAKAGE: weights on/before {cutoff.date()} changed when future data was truncated"
            ]
    return True, []


def run_gate1(
    *,
    card: StrategyCard,
    preset: PresetSpec,
    weights_df: pd.DataFrame,
    market_data: pd.DataFrame,
    mode: str,
    builder: StrategyBuilder | None = None,
    factor_manifest: FactorManifest | None = None,
    reference_bundle: ReferenceBundle | None = None,
) -> Gate1Result:
    """Execute Gate 1 checks; any failure is fail-all across the strategy."""
    reasons: list[str] = []
    warnings: list[str] = []

    reasons.extend(card.validate())

    norm_w, w_errs = validate_target_weights_frame(weights_df)
    reasons.extend(w_errs)

    if not w_errs and not norm_w.empty and (norm_w["weight"] > card.max_single_stock_weight + 1e-6).any():
        warnings.append("raw weights exceed card.max_single_stock_weight (clipped in sizing)")

    mf_res = validate_card_against_manifest(card, factor_manifest)
    if not mf_res.passed:
        reasons.extend(mf_res.reasons)

    if reference_bundle is not None and reference_bundle.production_feeds_catalog:
        missing_feeds = [
            f for f in card.required_data_feeds if f not in reference_bundle.production_feeds_catalog
        ]
        if missing_feeds:
            reasons.append(
                f"MISSING_PRODUCTION_FEEDS: {missing_feeds} not in production_feeds_catalog.json"
            )

    causality_ok: bool | None = None
    determinism_ok: bool | None = None

    if mode == "entrypoint":
        if builder is None:
            reasons.append("entrypoint mode requires callable builder")
        else:
            ctx_a = StrategyContext(
                market_data=market_data.copy(),
                as_of=None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            ctx_b = StrategyContext(
                market_data=market_data.copy(),
                as_of=None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            w_a, err_a = validate_target_weights_frame(builder(ctx_a))
            w_b, err_b = validate_target_weights_frame(builder(ctx_b))
            if err_a or err_b:
                determinism_ok = False
                reasons.extend(err_a + err_b)
            elif compute_weights_sha256(w_a) != compute_weights_sha256(w_b):
                determinism_ok = False
                reasons.append("NON_DETERMINISTIC: repeated seed=0 runs produced different weights")
            else:
                determinism_ok = True

            if w_errs:
                causality_ok = False
            else:
                causality_ok, c_errs = _run_5cutoff_causality(builder, market_data, card, preset, norm_w)
                reasons.extend(c_errs)

    return Gate1Result(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        soft_warnings=tuple(warnings),
        causality_5cutoff_pass=causality_ok,
        determinism_0seed_pass=determinism_ok,
        manifest_commit=mf_res.manifest_commit,
    )
