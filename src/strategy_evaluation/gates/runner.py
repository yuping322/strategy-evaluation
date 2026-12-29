"""Single-strategy multi-preset Gate 1-5 orchestrator (strategy-eval check)."""

from __future__ import annotations

import gc
import hashlib
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import (
    finite_float_or,
    is_finite_number,
    normalize_date_series,
    sanitize_filename_token,
)
from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts.card import PresetSpec, StrategyCard, compute_logic_sha256
from strategy_evaluation.contracts.factor_manifest import FactorManifest
from strategy_evaluation.contracts.protocol import (
    StrategyBuilder,
    StrategyContext,
    compute_weights_sha256,
    validate_target_weights_frame,
)
from strategy_evaluation.execution.replay import (
    PreparedMarketPanel,
    ReplayConfig,
    prepare_market_panel,
    run_strategy_replay,
)
from strategy_evaluation.gates.gate1_contract_causality import Gate1Result, run_gate1
from strategy_evaluation.gates.gate2_tradability_stress import run_gate2
from strategy_evaluation.gates.gate3_overfit_alpha import run_gate3
from strategy_evaluation.gates.gate4_orthogonality import ALLOWED_ORTHO_SCOPES, run_gate4
from strategy_evaluation.ledger.trial_ledger import TrialLedger
from strategy_evaluation.passport.report import render_strategy_passport_md
from strategy_evaluation.passport.schema import (
    STRATEGY_PASSPORT_SCHEMA,
    PresetEvaluationSummary,
    StrategyPassport,
)


def _mean_consecutive_weight_overlap(norm_w: pd.DataFrame) -> float:
    """Measure average consecutive-signal-day portfolio overlap in [0, 1].

    Daily target-portfolio frames (already held/smoothed) have high day-over-day overlap (>= 0.85),
    whereas daily new-entry cohort signals (e.g. e5c emitting fresh daily entries held for H days)
    turn over substantially from day to day (< 0.85).
    """
    if norm_w.empty:
        return 1.0
    w = norm_w.copy()
    w["date"] = normalize_date_series(w["date"])
    dates = sorted(w["date"].unique())
    if len(dates) < 3:
        return 1.0
    # Sample up to 30 consecutive pairs for O(1) speed
    step = max(1, (len(dates) - 1) // 30)
    by_date = {
        dt: grp.set_index("symbol")["weight"].to_dict()
        for dt, grp in w.groupby("date", sort=False)
    }
    overlaps: list[float] = []
    for i in range(1, len(dates), step):
        prev_d = by_date.get(dates[i - 1], {})
        cur_d = by_date.get(dates[i], {})
        denom = max(sum(cur_d.values()), sum(prev_d.values()), 1e-12)
        inter = sum(min(cur_d.get(k, 0.0), prev_d.get(k, 0.0)) for k in set(cur_d) & set(prev_d))
        overlaps.append(inter / denom)
    return float(np.mean(overlaps)) if overlaps else 1.0


def _resolve_replay_semantics(
    norm_w: pd.DataFrame,
    panel: PreparedMarketPanel,
    card: StrategyCard,
    carry_forward_override: bool,
) -> tuple[int, bool]:
    """Resolve (hold_days, carry_forward_weights) cleanly from card.signal_semantics and signal cadence.

    Fixes two v0.3.2 replay distortions:
    1) Monthly/periodic rebalance strategies no longer liquidate to 0% cash on 21-23 trading day months
       (defaults to carry_forward_weights=True when rebalance_type=='periodic' and signals are sparse).
    2) Daily-entry cohort strategies (e.g., e5c with hold_days=10) are expanded across hold_days
       instead of being forced into 1-day full-portfolio round-trips.
    """
    sem = getattr(card, "signal_semantics", "auto") or "auto"
    if sem == "entry_cohort":
        return max(1, int(card.hold_days)), False
    if sem == "target_portfolio":
        return 1, (card.rebalance_type == "periodic" or carry_forward_override)

    if carry_forward_override:
        return 1, True
    if norm_w.empty:
        return 1, False

    if card.rebalance_type == "event":
        return max(1, int(card.hold_days)), False

    # Periodic strategy with auto semantics
    norm_dates = normalize_date_series(norm_w["date"])
    sig_dates = norm_dates.nunique()
    d_min = norm_dates.min()
    d_max = norm_dates.max()
    span_days = int(((panel.close_mat.index >= d_min) & (panel.close_mat.index <= d_max)).sum())
    if span_days <= 0:
        return 1, False

    coverage = sig_dates / span_days
    if coverage < 0.60:
        # Sparse periodic rebalance dates (monthly/biweekly/N-day): carry forward cleanly until next rebalance
        return 1, True

    # Dense daily signals on a periodic strategy with hold_days > 1:
    # distinguish daily-entry cohorts (low day-to-day overlap) from already-smoothed daily target portfolios.
    if int(card.hold_days) > 1:
        overlap = _mean_consecutive_weight_overlap(norm_w)
        if overlap < 0.85:
            return int(card.hold_days), False
    return 1, False


def evaluate_strategy(
    *,
    card: StrategyCard,
    market_data: pd.DataFrame | None = None,
    mode: str,
    builder: StrategyBuilder | None = None,
    signals_df: pd.DataFrame | None = None,
    factor_manifest: FactorManifest | None = None,
    reference_bundle: ReferenceBundle | None = None,
    ortho_scope: str = "incremental",
    output_dir: str | Path = "artifacts/strategy_eval",
    ledger_path: str | Path = "var/strategy_eval/trial_ledger.jsonl",
    passport_ttl_days: int = 90,
    benchmark_returns: pd.Series | None = None,
    benchmark_name: str | None = None,
    prepared_panel: PreparedMarketPanel | None = None,
    carry_forward_weights: bool = False,
) -> StrategyPassport:
    """Run Gate 1-5 across all declared presets (<=3), persist weights & issue StrategyPassport."""
    if mode not in ("entrypoint", "signals"):
        raise ValueError(f"mode must be 'entrypoint' or 'signals', got {mode!r}")
    if ortho_scope not in ALLOWED_ORTHO_SCOPES:
        raise ValueError(f"ortho_scope must be in {ALLOWED_ORTHO_SCOPES}, got {ortho_scope!r}")
    if not isinstance(carry_forward_weights, bool):
        raise ValueError(f"carry_forward_weights must be a bool, got {carry_forward_weights!r}")
    if market_data is None and prepared_panel is None:
        raise ValueError("Either market_data or prepared_panel must be provided")
    if mode == "entrypoint" and market_data is None:
        raise ValueError("entrypoint mode requires raw market_data DataFrame")
    if (
        not is_finite_number(passport_ttl_days)
        or int(float(passport_ttl_days)) != float(passport_ttl_days)
        or int(float(passport_ttl_days)) < 1
    ):
        raise ValueError(f"passport_ttl_days must be an integer >= 1, got {passport_ttl_days!r}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    returns_dir = out_dir / "returns"
    returns_dir.mkdir(parents=True, exist_ok=True)

    ledger = TrialLedger(ledger_path)
    prior_trials = ledger.count_trials(scope="strategy", family_id=card.effective_family_id)
    prior_global_trials = ledger.count_global_trials(scope="strategy")
    card_errs = card.validate()
    if card_errs:
        try:
            logic_sha = compute_logic_sha256(builder, card)
        except ValueError:
            logic_sha = ""
    else:
        logic_sha = compute_logic_sha256(builder, card)
    now_dt = datetime.now(timezone.utc)
    exp_dt = now_dt + timedelta(days=passport_ttl_days)
    bundle_ver = reference_bundle.bundle_version if reference_bundle else "standalone"

    if card_errs:
        passport = StrategyPassport(
            schema_version=STRATEGY_PASSPORT_SCHEMA,
            mode=mode,
            verdict="REJECT",
            strategy_id=card.strategy_id or "UNKNOWN",
            family_id=card.effective_family_id or "UNKNOWN",
            track=card.track,
            orthogonality_scope=ortho_scope,
            logic_sha256=logic_sha,
            bundle_version=bundle_ver,
            manifest_commit=None,
            trial_count=prior_trials,
            approved_presets=(),
            rejected_presets={"card": card_errs},
            preset_results={},
            recommended_weight_range=(0.0, 0.0),
            soft_warnings=(),
            reasons=tuple(card_errs),
            issued_at=now_dt.isoformat(),
            expires_at=exp_dt.isoformat(),
            version=card.version,
            max_portfolio_weight=finite_float_or(card.max_portfolio_weight, 0.0),
            qualified_functions=card.qualified_functions,
            implementation_form=card.implementation_form,
            max_gross_capacity_cny=(
                float(card.max_gross_capacity_cny)
                if card.max_gross_capacity_cny is not None and is_finite_number(card.max_gross_capacity_cny)
                else None
            ),
            style_groups=card.style_groups,
            approved_horizons=card.approved_horizons,
        )
        safe_sid = sanitize_filename_token(passport.strategy_id, fallback="INVALID_STRATEGY_ID")
        passport.save(out_dir / f"{safe_sid}_passport.json")
        (out_dir / f"{safe_sid}_passport.md").write_text(
            render_strategy_passport_md(passport), encoding="utf-8"
        )
        return passport

    # Prepare panel once across all presets (reusing caller-supplied PreparedMarketPanel if provided)
    panel = prepared_panel if prepared_panel is not None else prepare_market_panel(market_data)  # type: ignore[arg-type]
    eff_bench_name = benchmark_name or (card.benchmark if benchmark_returns is not None and card.benchmark else "EW_FullA")

    gate1_fail_all_reasons: list[str] = []
    approved: list[str] = []
    rejected: dict[str, list[str]] = {}
    preset_results: dict[str, dict] = {}
    all_warnings: list[str] = []
    manifest_commit: str | None = None
    best_weight_range = (0.0, 0.0)
    best_score: tuple[float, float] = (-1e9, -1e9)
    trials_used = prior_trials

    # Phase 1: Run Gate 1 across ALL presets first so any Gate 1 fail-all prevents orphaned
    # weights/returns files or contradictory PASS ledger entries for earlier presets.
    phase1_passed: list[tuple[PresetSpec, pd.DataFrame, Gate1Result]] = []
    for preset in card.presets:
        if mode == "entrypoint":
            assert builder is not None
            assert market_data is not None
            ctx = StrategyContext(
                market_data=market_data.copy(),
                as_of=None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            raw_w = builder(ctx)
        else:
            if signals_df is None:
                raise ValueError("signals mode requires signals_df")
            raw_w = signals_df.copy()

        norm_w, _ = validate_target_weights_frame(raw_w)

        g1 = run_gate1(
            card=card,
            preset=preset,
            weights_df=raw_w,
            market_data=market_data if market_data is not None else pd.DataFrame(),
            mode=mode,
            builder=builder,
            factor_manifest=factor_manifest,
            reference_bundle=reference_bundle,
            valid_symbols=frozenset(str(c) for c in panel.close_mat.columns),
        )
        manifest_commit = manifest_commit or g1.manifest_commit
        all_warnings.extend(g1.soft_warnings)

        if not g1.passed:
            gate1_fail_all_reasons.extend(f"[{preset.name}] {r}" for r in g1.reasons)
            rejected[preset.name] = list(g1.reasons)
            preset_results[preset.name] = asdict(
                PresetEvaluationSummary(
                    preset=preset.name,
                    passed=False,
                    weights_path=None,
                    weights_sha256=None,
                    fill_ratio_50w=0.0,
                    fill_ratio_100w=0.0,
                    excess_cagr_2x=0.0,
                    ann_turnover_1way=0.0,
                    nw_alpha_ann=0.0,
                    nw_tstat=0.0,
                    pbo_cscv=1.0,
                    dsr=0.0,
                    max_corr=1.0,
                    delta_sharpe_full=0.0,
                    delta_mdd_full=0.0,
                    delta_sharpe_fpe=0.0,
                    reasons=g1.reasons,
                    soft_warnings=g1.soft_warnings,
                )
            )
        else:
            phase1_passed.append((preset, norm_w, g1))

    if gate1_fail_all_reasons:
        for preset in card.presets:
            trials_used += 1
            if preset.name not in preset_results:
                fail_note = tuple(gate1_fail_all_reasons)
                rejected[preset.name] = list(fail_note)
                preset_results[preset.name] = asdict(
                    PresetEvaluationSummary(
                        preset=preset.name,
                        passed=False,
                        weights_path=None,
                        weights_sha256=None,
                        fill_ratio_50w=0.0,
                        fill_ratio_100w=0.0,
                        excess_cagr_2x=0.0,
                        ann_turnover_1way=0.0,
                        nw_alpha_ann=0.0,
                        nw_tstat=0.0,
                        pbo_cscv=1.0,
                        dsr=0.0,
                        max_corr=1.0,
                        delta_sharpe_full=0.0,
                        delta_mdd_full=0.0,
                        delta_sharpe_fpe=0.0,
                        reasons=fail_note,
                        soft_warnings=(),
                    )
                )
            ledger.record(
                scope="strategy",
                family_id=card.effective_family_id,
                subject_id=card.strategy_id,
                preset_or_profile=preset.name,
                verdict="REJECT",
                sharpe=0.0,
                meta={"gate1_fail_all": True},
            )
        phase1_passed = []

    batch_dsr_trials = max(prior_trials, prior_global_trials) + max(1, len(card.presets))
    for preset, norm_w, g1 in phase1_passed:
        trials_used += 1
        eff_hold_days, eff_carry_fwd = _resolve_replay_semantics(
            norm_w, panel, card, carry_forward_weights
        )
        replay = run_strategy_replay(
            norm_w,
            panel,
            ReplayConfig(
                max_single_stock_weight=card.max_single_stock_weight,
                max_industry_weight=card.max_industry_weight,
                tranche_divisor=preset.tranche_divisor or 1,
                hold_days=eff_hold_days,
                carry_forward_weights=eff_carry_fwd,
                enforce_risk_caps=True,
                execution_timing=card.execution_timing,
                benchmark_returns=benchmark_returns,
                benchmark_name=eff_bench_name,
            ),
        )
        g2 = run_gate2(card=card, replay=replay)
        g3 = run_gate3(
            replay=replay,
            pit_factors_5f=reference_bundle.pit_factors_5f if reference_bundle else None,
            n_trials=max(batch_dsr_trials, trials_used),
        )
        g4 = run_gate4(
            replay=replay,
            reference_bundle=reference_bundle,
            ortho_scope=ortho_scope,
        )

        p_reasons = list(g2.reasons) + list(g3.reasons) + list(g4.reasons)
        p_warnings = list(g1.soft_warnings) + list(g2.soft_warnings) + list(g3.soft_warnings) + list(g4.soft_warnings)
        all_warnings.extend(p_warnings)
        p_passed = len(p_reasons) == 0

        w_rel_path: str | None = None
        w_sha: str | None = None
        r_rel_path: str | None = None
        r_sha: str | None = None
        if p_passed:
            approved.append(preset.name)
            score = (float(g4.delta_sharpe_full), float(g2.excess_cagr_2x))
            if score > best_score:
                best_score = score
                best_weight_range = g4.recommended_weight_range
            w_file = weights_dir / f"{card.strategy_id}__{preset.name}.parquet"
            norm_w.to_parquet(w_file, index=False)
            w_rel_path = str(w_file.relative_to(out_dir))
            w_sha = compute_weights_sha256(norm_w)
            ret_df = pd.DataFrame(
                {
                    "date": replay.daily_returns_1x.index,
                    "net_return_1x": replay.daily_returns_1x.to_numpy(dtype=float),
                    "net_return_2x": replay.daily_returns_2x.reindex(replay.daily_returns_1x.index).to_numpy(dtype=float),
                }
            )
            r_file = returns_dir / f"{card.strategy_id}__{preset.name}.parquet"
            ret_df.to_parquet(r_file, index=False)
            r_rel_path = str(r_file.relative_to(out_dir))
            r_sha = hashlib.sha256(r_file.read_bytes()).hexdigest()
        else:
            rejected[preset.name] = p_reasons

        summary = PresetEvaluationSummary(
            preset=preset.name,
            passed=p_passed,
            weights_path=w_rel_path,
            weights_sha256=w_sha,
            fill_ratio_50w=finite_float_or(g2.fill_ratio_50w, 0.0),
            fill_ratio_100w=finite_float_or(g2.fill_ratio_100w, 0.0),
            excess_cagr_2x=finite_float_or(g2.excess_cagr_2x, 0.0),
            ann_turnover_1way=finite_float_or(g2.ann_turnover_1way, 0.0),
            nw_alpha_ann=finite_float_or(g3.nw_alpha_ann, 0.0),
            nw_tstat=finite_float_or(g3.nw_tstat, 0.0),
            pbo_cscv=finite_float_or(g3.pbo_cscv, 1.0),
            dsr=finite_float_or(g3.dsr, 0.0),
            max_corr=finite_float_or(g4.max_corr, 1.0),
            delta_sharpe_full=finite_float_or(g4.delta_sharpe_full, 0.0),
            delta_mdd_full=finite_float_or(g4.delta_mdd_full, 0.0),
            delta_sharpe_fpe=finite_float_or(g4.delta_sharpe_fpe, 0.0),
            delta_sharpe_recent=finite_float_or(g4.delta_sharpe_fpe, 0.0),
            reasons=tuple(p_reasons),
            soft_warnings=tuple(p_warnings),
            returns_path=r_rel_path,
            returns_sha256=r_sha,
            replay_hold_days=eff_hold_days,
            replay_carry_forward=eff_carry_fwd,
        )
        preset_results[preset.name] = asdict(summary)
        ledger.record(
            scope="strategy",
            family_id=card.effective_family_id,
            subject_id=card.strategy_id,
            preset_or_profile=preset.name,
            verdict="PASS" if (p_passed and mode == "entrypoint") else ("PRELIMINARY" if p_passed else "REJECT"),
            sharpe=replay.sharpe_1x,
            meta={"excess_cagr_2x": replay.excess_cagr_2x, "benchmark": replay.benchmark_name},
        )
        gc.collect()

    # Gate 1 fail-all overrides any passing preset
    final_reasons: list[str] = []
    if gate1_fail_all_reasons:
        approved = []
        final_reasons.extend(gate1_fail_all_reasons)
        verdict = "REJECT"
    elif not approved:
        for pname, rlist in rejected.items():
            final_reasons.extend(f"[{pname}] {r}" for r in rlist)
        verdict = "REJECT"
    elif mode == "signals":
        verdict = "PRELIMINARY"
    else:
        verdict = "PASS"

    # Rebalance cadence may be relative to the first input session. The first
    # weight can be much later, after the strategy's warmup.
    history_start = None
    if verdict == "PASS" and market_data is not None:
        history_start = normalize_date_series(market_data["date"]).min().date().isoformat()
    passport = StrategyPassport(
        schema_version=STRATEGY_PASSPORT_SCHEMA,
        mode=mode,
        verdict=verdict,
        history_start=history_start,
        strategy_id=card.strategy_id,
        family_id=card.effective_family_id,
        track=card.track,
        orthogonality_scope=ortho_scope,
        logic_sha256=logic_sha,
        bundle_version=bundle_ver,
        manifest_commit=manifest_commit,
        trial_count=trials_used,
        approved_presets=tuple(approved),
        rejected_presets=rejected,
        preset_results=preset_results,
        recommended_weight_range=best_weight_range if approved else (0.0, 0.0),
        soft_warnings=tuple(dict.fromkeys(all_warnings)),
        reasons=tuple(final_reasons),
        issued_at=now_dt.isoformat(),
        expires_at=exp_dt.isoformat(),
        version=card.version,
        max_portfolio_weight=card.max_portfolio_weight,
        qualified_functions=card.qualified_functions,
        implementation_form=card.implementation_form,
        max_gross_capacity_cny=card.max_gross_capacity_cny,
        style_groups=card.style_groups,
        approved_horizons=card.approved_horizons,
    )
    passport.save(out_dir / f"{card.strategy_id}_passport.json")
    (out_dir / f"{card.strategy_id}_passport.md").write_text(
        render_strategy_passport_md(passport), encoding="utf-8"
    )
    return passport
