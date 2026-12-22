"""Offline multi-strategy portfolio admission & netted stress audit runner (strategy-eval portfolio).

Performs NO numerical portfolio optimization (online/nearline weight control plane belongs to FPE).
Accepts either a static portfolio_profile YAML or an FPE portfolio_release.json for offline verification."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.execution.portfolio_netting import (
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import ReplayConfig, run_strategy_replay
from strategy_evaluation.gates.gate4_orthogonality import run_gate4
from strategy_evaluation.ledger.trial_ledger import TrialLedger
from strategy_evaluation.passport.report import render_portfolio_passport_md
from strategy_evaluation.passport.schema import (
    PORTFOLIO_PASSPORT_SCHEMA,
    PortfolioPassport,
    verify_strategy_passport,
)



def load_fpe_release_as_profile(
    release_path: str | Path,
    *,
    passports_dir: str | Path,
    preset_selection: dict[str, str] | None = None,
    overlay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert an FPE STRATEGY_BUDGET portfolio_release.json into an offline audit profile."""
    raw = json.loads(Path(release_path).read_text(encoding="utf-8"))
    if raw.get("decision_level") and raw.get("decision_level") != "STRATEGY_BUDGET":
        raise ValueError(
            f"Unsupported FPE decision_level={raw.get('decision_level')!r}; "
            "offline sleeve audit currently supports STRATEGY_BUDGET releases"
        )
    p_dir = Path(passports_dir)
    sleeves: list[dict[str, Any]] = []
    for row in raw.get("allocations") or []:
        if not row.get("selected", True):
            continue
        alloc = float(row.get("allocation", 0.0))
        if alloc <= 1e-9:
            continue
        sid = str(row["strategy_id"])
        preset = (preset_selection or {}).get(sid)
        if not preset:
            pp_path = p_dir / f"{sid}_passport.json"
            if pp_path.exists():
                pp_raw = json.loads(pp_path.read_text(encoding="utf-8"))
                approved = pp_raw.get("approved_presets") or []
                preset = str(approved[0]) if approved else ""
            else:
                preset = ""
        sleeves.append({"strategy_id": sid, "preset": preset, "weight": alloc})
    return {
        "portfolio_id": str(raw.get("portfolio_release_id") or raw.get("run_id") or "fpe_release_audit"),
        "overlay": dict(overlay or {}),
        "sleeves": sleeves,
    }


def evaluate_portfolio(
    *,
    profile_source: str | Path | dict[str, Any] | None = None,
    fpe_release_path: str | Path | None = None,
    preset_selection: dict[str, str] | None = None,
    passports_dir: str | Path,
    market_data: pd.DataFrame,
    reference_bundle: ReferenceBundle | None = None,
    ortho_scope: str = "incremental",
    output_dir: str | Path = "artifacts/portfolio_eval",
    ledger_path: str | Path = "var/strategy_eval/trial_ledger.jsonl",
    passport_ttl_days: int = 90,
    benchmark_returns: pd.Series | None = None,
    benchmark_name: str | None = None,
) -> PortfolioPassport:
    """Verify approved presets, run cross-strategy netting & issue PortfolioPassport + locked profile."""
    if fpe_release_path is not None:
        profile = load_fpe_release_as_profile(
            fpe_release_path,
            passports_dir=passports_dir,
            preset_selection=preset_selection,
        )
    elif isinstance(profile_source, (str, Path)):
        profile = yaml.safe_load(Path(profile_source).read_text(encoding="utf-8")) or {}
    elif isinstance(profile_source, dict):
        profile = dict(profile_source)
    else:
        raise ValueError("evaluate_portfolio requires either profile_source or fpe_release_path")

    portfolio_id = str(profile.get("portfolio_id", "unnamed_portfolio"))
    overlay_cfg = profile.get("overlay") or {}
    overlay = PortfolioOverlay(
        max_single_stock_weight=float(overlay_cfg.get("max_single_stock_weight", 0.06)),
        max_industry_weight=float(overlay_cfg.get("max_industry_weight", 0.20)),
        overlap_policy=str(overlay_cfg.get("overlap_policy", "weighted_sum")),
        cash_sweep_symbol=overlay_cfg.get("cash_sweep_symbol"),
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_dir = Path(passports_dir)
    ledger = TrialLedger(ledger_path)
    trials_used = ledger.count_trials(scope="portfolio", family_id=portfolio_id) + 1

    now_dt = datetime.now(timezone.utc)
    exp_dt = now_dt + timedelta(days=passport_ttl_days)

    reasons: list[str] = []
    warnings: list[str] = []
    sleeve_inputs: list[PortfolioSleeveInput] = []
    sleeve_meta: list[dict[str, Any]] = []

    raw_sleeves = profile.get("sleeves") or []
    if not raw_sleeves:
        reasons.append("portfolio profile has no sleeves defined")

    total_w = sum(float(s.get("weight", 0.0)) for s in raw_sleeves)
    if total_w <= 0.0 or total_w > 1.0 + 1e-6:
        reasons.append(f"invalid sum of sleeve weights: {total_w:.4f} (must be in (0, 1])")

    for sl in raw_sleeves:
        sid = str(sl.get("strategy_id", ""))
        preset = str(sl.get("preset", ""))
        alloc = float(sl.get("weight", 0.0))
        pp_path = p_dir / f"{sid}_passport.json"
        if not pp_path.exists():
            reasons.append(f"missing passport for sleeve strategy_id={sid!r}: {pp_path}")
            continue

        ver = verify_strategy_passport(pp_path, verify_weights=True, now=now_dt)
        if not ver.valid:
            reasons.extend(f"[{sid}] {e}" for e in ver.errors)
            continue

        pp_raw = json.loads(pp_path.read_text(encoding="utf-8"))
        approved = pp_raw.get("approved_presets") or []
        if preset not in approved:
            reasons.append(
                f"PRESET_NOT_WHITELISTED: sleeve {sid!r} requested preset={preset!r}, "
                f"approved_presets={approved}"
            )
            continue

        p_info = (pp_raw.get("preset_results") or {}).get(preset) or {}
        w_path = Path(p_info["weights_path"])
        if not w_path.is_absolute():
            w_path = (pp_path.parent / w_path).resolve()
        w_df = pd.read_parquet(w_path)

        sleeve_inputs.append(
            PortfolioSleeveInput(strategy_id=sid, preset=preset, weight=alloc, weights_df=w_df)
        )
        sleeve_meta.append(
            {
                "strategy_id": sid,
                "preset": preset,
                "weight": alloc,
                "weights_sha256": p_info["weights_sha256"],
            }
        )

    if reasons:
        pp = PortfolioPassport(
            schema_version=PORTFOLIO_PASSPORT_SCHEMA,
            verdict="REJECT",
            portfolio_id=portfolio_id,
            sleeves=sleeve_meta,
            netting_policy=overlay.overlap_policy,
            overlay_caps={
                "max_single_stock_weight": overlay.max_single_stock_weight,
                "max_industry_weight": overlay.max_industry_weight,
                "cash_sweep_symbol": overlay.cash_sweep_symbol,
            },
            trial_count=trials_used,
            unnetted_ann_turnover=0.0,
            netted_ann_turnover=0.0,
            netting_savings_ratio=0.0,
            fill_ratio_50w=0.0,
            fill_ratio_100w=0.0,
            excess_cagr_2x=0.0,
            delta_sharpe_full=0.0,
            delta_mdd_full=0.0,
            delta_sharpe_fpe=0.0,
            soft_warnings=tuple(warnings),
            reasons=tuple(reasons),
            issued_at=now_dt.isoformat(),
            expires_at=exp_dt.isoformat(),
        )
        pp.save(out_dir / f"{portfolio_id}_passport.json")
        (out_dir / f"{portfolio_id}_report.md").write_text(
            render_portfolio_passport_md(pp), encoding="utf-8"
        )
        ledger.record(
            scope="portfolio",
            family_id=portfolio_id,
            subject_id=portfolio_id,
            preset_or_profile=portfolio_id,
            verdict="REJECT",
            sharpe=0.0,
            meta={"reasons": reasons},
        )
        return pp

    ind_map: dict[str, str] | None = None
    if "industry" in market_data.columns:
        ind_map = (
            market_data.dropna(subset=["industry"])
            .drop_duplicates(subset=["symbol"], keep="last")
            .set_index("symbol")["industry"]
            .astype(str)
            .to_dict()
        )

    netted = combine_sleeve_weights(sleeve_inputs, overlay=overlay, industries=ind_map)
    replay = run_strategy_replay(
        netted.combined_weights,
        market_data,
        ReplayConfig(
            max_single_stock_weight=overlay.max_single_stock_weight,
            max_industry_weight=overlay.max_industry_weight,
            tranche_divisor=1,
            benchmark_returns=benchmark_returns,
            benchmark_name=benchmark_name,
        ),
    )

    if replay.fill_ratio_50w < 0.90:
        reasons.append(f"PORTFOLIO_50W_FILL_LOW: {replay.fill_ratio_50w:.3f} < 0.90")
    if replay.fill_ratio_100w < 0.90:
        reasons.append(f"PORTFOLIO_100W_FILL_LOW: {replay.fill_ratio_100w:.3f} < 0.90")
    if replay.excess_cagr_2x <= 0.0:
        reasons.append(f"PORTFOLIO_2X_COST_FAIL: excess_cagr_2x={replay.excess_cagr_2x:.4f} <= 0")

    g4 = run_gate4(
        replay=replay,
        reference_bundle=reference_bundle,
        ortho_scope=ortho_scope,
    )
    warnings.extend(g4.soft_warnings)
    if not g4.passed:
        reasons.extend(g4.reasons)

    verdict = "PASS" if not reasons else "REJECT"
    pp = PortfolioPassport(
        schema_version=PORTFOLIO_PASSPORT_SCHEMA,
        verdict=verdict,
        portfolio_id=portfolio_id,
        sleeves=sleeve_meta,
        netting_policy=overlay.overlap_policy,
        overlay_caps={
            "max_single_stock_weight": overlay.max_single_stock_weight,
            "max_industry_weight": overlay.max_industry_weight,
            "cash_sweep_symbol": overlay.cash_sweep_symbol,
        },
        trial_count=trials_used,
        unnetted_ann_turnover=netted.unnetted_ann_turnover,
        netted_ann_turnover=netted.netted_ann_turnover,
        netting_savings_ratio=netted.netting_savings_ratio,
        fill_ratio_50w=replay.fill_ratio_50w,
        fill_ratio_100w=replay.fill_ratio_100w,
        excess_cagr_2x=replay.excess_cagr_2x,
        delta_sharpe_full=g4.delta_sharpe_full,
        delta_mdd_full=g4.delta_mdd_full,
        delta_sharpe_fpe=g4.delta_sharpe_fpe,
        soft_warnings=tuple(dict.fromkeys(warnings)),
        reasons=tuple(reasons),
        issued_at=now_dt.isoformat(),
        expires_at=exp_dt.isoformat(),
    )
    pp.save(out_dir / f"{portfolio_id}_passport.json")
    (out_dir / f"{portfolio_id}_report.md").write_text(
        render_portfolio_passport_md(pp), encoding="utf-8"
    )
    if verdict == "PASS":
        locked = {
            "schema_version": "portfolio_profile/1.0",
            "portfolio_id": portfolio_id,
            "locked_at": now_dt.isoformat(),
            "overlay": pp.overlay_caps | {"overlap_policy": overlay.overlap_policy},
            "sleeves": sleeve_meta,
        }
        (out_dir / f"{portfolio_id}_locked.yaml").write_text(
            yaml.safe_dump(locked, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    ledger.record(
        scope="portfolio",
        family_id=portfolio_id,
        subject_id=portfolio_id,
        preset_or_profile=portfolio_id,
        verdict=verdict,
        sharpe=replay.sharpe_1x,
        meta={"netting_savings": netted.netting_savings_ratio},
    )
    return pp
