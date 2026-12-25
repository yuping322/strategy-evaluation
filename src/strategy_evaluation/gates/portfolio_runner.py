"""Offline multi-strategy portfolio admission & netted stress audit runner (strategy-eval portfolio).

Performs NO numerical portfolio optimization (online/nearline weight control plane belongs to FPE).
Accepts either a static portfolio_profile YAML or an FPE portfolio_release.json for offline verification."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from strategy_evaluation._normalize import is_finite_number, normalize_date_series
from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts._json import loads_strict_json
from strategy_evaluation.contracts.protocol import normalize_signals_frame
from strategy_evaluation.execution.portfolio_netting import (
    ALLOWED_OVERLAP_POLICIES,
    PortfolioOverlay,
    PortfolioSleeveInput,
    combine_sleeve_weights,
)
from strategy_evaluation.execution.replay import (
    ReplayConfig,
    _expand_periodic_weights,
    prepare_market_panel,
    run_strategy_replay,
)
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
    raw = loads_strict_json(Path(release_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"FPE release JSON root must be an object, got {type(raw).__name__}")
    if raw.get("decision_level") and raw.get("decision_level") != "STRATEGY_BUDGET":
        raise ValueError(
            f"Unsupported FPE decision_level={raw.get('decision_level')!r}; "
            "offline sleeve audit currently supports STRATEGY_BUDGET releases"
        )
    p_dir = Path(passports_dir)
    sleeves: list[dict[str, Any]] = []
    for row in raw.get("allocations") or []:
        if not isinstance(row, dict) or not row.get("selected", True):
            continue
        raw_alloc = row.get("allocation", 0.0)
        if not is_finite_number(raw_alloc):
            continue
        alloc = float(raw_alloc)
        if alloc <= 1e-9:
            continue
        sid = str(row.get("strategy_id") or "")
        if not sid:
            continue
        preset = (preset_selection or {}).get(sid)
        if not preset:
            pp_path = p_dir / f"{sid}_passport.json"
            if pp_path.exists():
                pp_raw = loads_strict_json(pp_path.read_text(encoding="utf-8"))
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
        loaded_prof = yaml.safe_load(Path(profile_source).read_text(encoding="utf-8"))
        if loaded_prof is None:
            profile = {}
        elif isinstance(loaded_prof, dict):
            profile = loaded_prof
        else:
            raise ValueError(f"Portfolio profile YAML root must be a mapping, got {type(loaded_prof).__name__}")
    elif isinstance(profile_source, dict):
        profile = dict(profile_source)
    else:
        raise ValueError("evaluate_portfolio requires either profile_source or fpe_release_path")

    portfolio_id = str(profile.get("portfolio_id", "unnamed_portfolio"))
    if "/" in portfolio_id or "\\" in portfolio_id or ".." in portfolio_id:
        raise ValueError(f"portfolio_id contains forbidden path characters: {portfolio_id!r}")
    overlay_cfg = profile.get("overlay") or {}
    if not isinstance(overlay_cfg, dict):
        raise ValueError(f"Portfolio overlay must be a mapping, got {type(overlay_cfg).__name__}")
    raw_msw = overlay_cfg.get("max_single_stock_weight", 0.06)
    raw_miw = overlay_cfg.get("max_industry_weight", 0.20)
    raw_pol = str(overlay_cfg.get("overlap_policy", "weighted_sum"))
    if not is_finite_number(raw_msw) or not (0.0 < float(raw_msw) <= 1.0):
        raise ValueError(f"overlay.max_single_stock_weight must be in (0, 1], got {raw_msw!r}")
    if not is_finite_number(raw_miw) or not (0.0 < float(raw_miw) <= 1.0):
        raise ValueError(f"overlay.max_industry_weight must be in (0, 1], got {raw_miw!r}")
    if raw_pol not in ALLOWED_OVERLAP_POLICIES:
        raise ValueError(f"overlay.overlap_policy must be in {ALLOWED_OVERLAP_POLICIES}, got {raw_pol!r}")
    overlay = PortfolioOverlay(
        max_single_stock_weight=float(raw_msw),
        max_industry_weight=float(raw_miw),
        overlap_policy=raw_pol,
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

    raw_sleeves_val = profile.get("sleeves")
    if raw_sleeves_val is None:
        raw_sleeves: list[dict[str, Any]] = []
    elif not isinstance(raw_sleeves_val, list):
        reasons.append(f"portfolio profile 'sleeves' must be a list, got {type(raw_sleeves_val).__name__}")
        raw_sleeves = []
    else:
        raw_sleeves = raw_sleeves_val
    if not raw_sleeves and not reasons:
        reasons.append("portfolio profile has no sleeves defined")

    seen_sleeves: set[tuple[str, str]] = set()
    valid_sleeve_dicts: list[tuple[str, str, float]] = []
    total_w = 0.0
    for sl in raw_sleeves:
        if not isinstance(sl, dict):
            reasons.append(f"invalid sleeve entry: expected mapping, got {type(sl).__name__}")
            continue
        sid_chk = str(sl.get("strategy_id", ""))
        preset_chk = str(sl.get("preset", ""))
        raw_w = sl.get("weight", 0.0)
        if not is_finite_number(raw_w) or float(raw_w) <= 0.0:
            reasons.append(f"invalid sleeve weight for {sid_chk!r}: {raw_w!r} (must be finite > 0)")
            alloc_chk = 0.0
        else:
            alloc_chk = float(raw_w)
            total_w += alloc_chk
        if (sid_chk, preset_chk) in seen_sleeves:
            reasons.append(f"duplicate sleeve entry: ({sid_chk!r}, {preset_chk!r})")
        seen_sleeves.add((sid_chk, preset_chk))
        valid_sleeve_dicts.append((sid_chk, preset_chk, alloc_chk))

    if valid_sleeve_dicts and (total_w <= 0.0 or total_w > 1.0 + 1e-6):
        reasons.append(f"invalid sum of sleeve weights: {total_w:.4f} (must be in (0, 1])")

    verified_sleeves: list[tuple[str, str, float, Path, dict[str, Any]]] = []
    for sid, preset, alloc in valid_sleeve_dicts:
        pp_path = p_dir / f"{sid}_passport.json"
        if not pp_path.exists():
            reasons.append(f"missing passport for sleeve strategy_id={sid!r}: {pp_path}")
            continue

        ver = verify_strategy_passport(pp_path, verify_weights=True, now=now_dt)
        if not ver.valid:
            reasons.extend(f"[{sid}] {e}" for e in ver.errors)
            continue

        pp_raw = loads_strict_json(pp_path.read_text(encoding="utf-8"))
        approved = pp_raw.get("approved_presets") or []
        if preset not in approved:
            reasons.append(
                f"PRESET_NOT_WHITELISTED: sleeve {sid!r} requested preset={preset!r}, "
                f"approved_presets={approved}"
            )
            continue

        max_pw = pp_raw.get("max_portfolio_weight")
        if max_pw is not None and alloc > float(max_pw) + 1e-6:
            warnings.append(
                f"WARN:SLEEVE_EXCEEDS_MAX_PORTFOLIO_WEIGHT ({sid}: {alloc:.2%} > {float(max_pw):.2%})"
            )

        p_info = (pp_raw.get("preset_results") or {}).get(preset) or {}
        w_path = Path(p_info["weights_path"])
        if not w_path.is_absolute():
            w_path = (pp_path.parent / w_path).resolve()
        verified_sleeves.append((sid, preset, alloc, w_path, p_info))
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

    panel = prepare_market_panel(market_data)
    cal_index = panel.close_mat.index
    for sid, preset, alloc, w_path, p_info in verified_sleeves:
        w_df = pd.read_parquet(w_path)
        sl_hold = int(p_info.get("replay_hold_days", 1) or 1)
        sl_cf = bool(p_info.get("replay_carry_forward", False))
        if (sl_hold > 1 or sl_cf) and not w_df.empty:
            w_tmp = normalize_signals_frame(w_df)
            w_tmp["date"] = normalize_date_series(w_tmp["date"])
            w_tmp["symbol"] = w_tmp["symbol"].astype(str)
            wide_sl = (
                w_tmp.pivot_table(index="date", columns="symbol", values="weight", aggfunc="sum")
                .reindex(index=cal_index)
                .fillna(0.0)
            )
            expanded_sl = _expand_periodic_weights(wide_sl, hold_days=sl_hold, carry_forward=sl_cf)
            stacked_sl = expanded_sl.stack().reset_index()
            stacked_sl.columns = ["date", "symbol", "weight"]
            w_df = stacked_sl[stacked_sl["weight"] > 1e-10].reset_index(drop=True)
        sleeve_inputs.append(
            PortfolioSleeveInput(strategy_id=sid, preset=preset, weight=alloc, weights_df=w_df)
        )

    ind_map: dict[str, str] | None = panel.ind_map or None

    netted = combine_sleeve_weights(sleeve_inputs, overlay=overlay, industries=ind_map)
    replay = run_strategy_replay(
        netted.combined_weights,
        panel,
        ReplayConfig(
            max_single_stock_weight=overlay.max_single_stock_weight,
            max_industry_weight=overlay.max_industry_weight,
            tranche_divisor=1,
            benchmark_returns=benchmark_returns,
            benchmark_name=benchmark_name or "EW_FullA",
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
