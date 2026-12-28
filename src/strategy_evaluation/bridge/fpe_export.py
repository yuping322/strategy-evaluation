"""Read-only contract bridge: compile verified StrategyPassports into FPE input bundles.

Maintains strict zero-import isolation: strategy-evaluation never imports `fpe`.
Emits FPE-consumable files for both decision levels:
- STRATEGY_BUDGET: role_evidence.yaml (role_evidence_set/1.0),
  run_bundle/standalone_strategy_daily_pnl.parquet, run_bundle/runtime_specs.json (runtime_specs/1.0),
  and base_profile.yaml.
- STOCK_TARGET: strategy_release.yaml (strategy_release/2.0) with approval_state='PAPER'
  (evaluation never self-promotes to ACTIVE; governance approval stays separate).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from strategy_evaluation import __version__ as _PKG_VERSION
from strategy_evaluation._normalize import is_finite_number, normalize_date_series
from strategy_evaluation.contracts._json import loads_strict_json
from strategy_evaluation.passport.schema import _resolve_contained_path, verify_strategy_passport

ALLOWED_APPROVAL_STATES = ("SHADOW", "PAPER", "ACTIVE")


@dataclass(frozen=True)
class FpeExportBundle:
    output_dir: Path
    role_evidence_path: Path
    strategy_release_path: Path
    base_profile_path: Path
    run_bundle_dir: Path
    exported_strategies: tuple[str, ...]
    skipped_strategies: dict[str, list[str]]


def _select_preset(
    pp_raw: Mapping[str, Any],
    preset_selection: Mapping[str, str] | None,
) -> tuple[str | None, str | None]:
    sid = str(pp_raw.get("strategy_id", ""))
    approved = list(pp_raw.get("approved_presets") or [])
    if not approved:
        return None, "passport has no approved_presets"
    if preset_selection and sid in preset_selection:
        chosen = str(preset_selection[sid])
        if chosen not in approved:
            return None, f"requested preset {chosen!r} not in approved_presets={approved}"
        return chosen, None
    return str(approved[0]), None


def export_passports_for_fpe(
    *,
    passports_dir: str | Path,
    output_dir: str | Path,
    preset_selection: Mapping[str, str] | None = None,
    scenario_id: str = "se_1x",
    approval_state: str = "PAPER",
    source_id: str = "strategy-evaluation",
    source_version: str = _PKG_VERSION,
    known_at: datetime | None = None,
    verify_weights: bool = True,
    fail_on_invalid: bool = False,
    allow_active_override: bool = False,
) -> FpeExportBundle:
    """Verify PASS strategy passports and emit FPE STRATEGY_BUDGET + STOCK_TARGET inputs."""
    for bname, bval in (
        ("verify_weights", verify_weights),
        ("fail_on_invalid", fail_on_invalid),
        ("allow_active_override", allow_active_override),
    ):
        if not isinstance(bval, bool):
            raise ValueError(f"{bname} must be a bool, got {bval!r}")
    if approval_state not in ALLOWED_APPROVAL_STATES:
        raise ValueError(
            f"approval_state={approval_state!r} not in allowed={ALLOWED_APPROVAL_STATES}"
        )
    if approval_state == "ACTIVE" and not allow_active_override:
        raise ValueError(
            "GOVERNANCE_BOUNDARY: strategy-evaluation never self-promotes to approval_state='ACTIVE'; "
            "pass allow_active_override=True only under explicit governance sign-off"
        )

    p_dir = Path(passports_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_bundle_dir = out_dir / "run_bundle"
    run_bundle_dir.mkdir(parents=True, exist_ok=True)

    ref_now = known_at or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    known_at_iso = ref_now.isoformat()

    passport_files = sorted(p_dir.glob("*_passport.json"))
    role_rows: list[dict[str, Any]] = []
    release_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    runtime_specs: dict[str, dict[str, Any]] = {}
    pnl_frames: list[pd.DataFrame] = []
    exported: list[str] = []
    seen_exported_sids: set[str] = set()
    skipped: dict[str, list[str]] = {}

    for pp_path in passport_files:
        try:
            raw = loads_strict_json(pp_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            err_msg = f"malformed passport JSON: {exc}"
            if fail_on_invalid:
                raise ValueError(f"Invalid strategy passport {pp_path.name!r}: {err_msg}") from exc
            skipped[pp_path.stem] = [err_msg]
            continue
        if not isinstance(raw, dict):
            err_msg = f"passport JSON root must be an object, got {type(raw).__name__}"
            if fail_on_invalid:
                raise ValueError(f"Invalid strategy passport {pp_path.name!r}: {err_msg}")
            skipped[pp_path.stem] = [err_msg]
            continue
        if raw.get("schema_version") != "strategy_passport/1.0":
            continue  # ignore portfolio passports or unrelated json files
        sid = str(raw.get("strategy_id") or pp_path.stem)
        if sid in seen_exported_sids:
            dup_msg = f"duplicate strategy_id={sid!r} in {pp_path.name}"
            if fail_on_invalid:
                raise ValueError(f"Duplicate strategy passport {sid!r}: {dup_msg}")
            skipped[f"{sid} ({pp_path.name})"] = [dup_msg]
            continue

        ver = verify_strategy_passport(pp_path, verify_weights=verify_weights, now=ref_now)
        if not ver.valid:
            errs = list(ver.errors)
            if fail_on_invalid:
                raise ValueError(f"Invalid strategy passport {sid!r}: {errs}")
            skipped[sid] = errs
            continue

        preset, preset_err = _select_preset(raw, preset_selection)
        if preset_err or preset is None:
            if fail_on_invalid:
                raise ValueError(f"Preset selection failed for {sid!r}: {preset_err}")
            skipped[sid] = [preset_err or "no preset selected"]
            continue

        p_info = (raw.get("preset_results") or {}).get(preset) or {}
        version = str(raw.get("version") or "1.0.0")
        family_id = str(raw.get("family_id") or sid)
        logic_sha = str(raw.get("logic_sha256") or "")
        weights_sha = str(p_info.get("weights_sha256") or "")
        raw_max_w = raw.get("max_portfolio_weight")
        if raw_max_w is None:
            max_w = 0.25
        elif is_finite_number(raw_max_w) and 0.0 < float(raw_max_w) <= 1.0:
            max_w = float(raw_max_w)
        else:
            err_msg = f"invalid max_portfolio_weight={raw_max_w!r}; must be finite in (0, 1]"
            if fail_on_invalid:
                raise ValueError(f"Invalid strategy passport {sid!r}: {err_msg}")
            skipped[sid] = [err_msg]
            continue
        rec_range = raw.get("recommended_weight_range") or [0.0, max_w]
        if isinstance(rec_range, (list, tuple)) and len(rec_range) == 2 and is_finite_number(rec_range[1]) and float(rec_range[1]) > 0:
            effective_max_w = min(max_w, float(rec_range[1]))
        else:
            effective_max_w = max_w

        raw_qf = raw.get("qualified_functions")
        q_funcs = list(raw_qf) if isinstance(raw_qf, (list, tuple)) and raw_qf else ["RETURN"]
        impl_form = str(raw.get("implementation_form") or "STANDALONE")
        raw_sg = raw.get("style_groups")
        style_groups = list(raw_sg) if isinstance(raw_sg, (list, tuple)) else []
        raw_hz = raw.get("approved_horizons")
        horizons = list(raw_hz) if isinstance(raw_hz, (list, tuple)) and raw_hz else ["5D", "20D"]
        max_cap_cny = raw.get("max_gross_capacity_cny")
        issued_at = str(raw.get("issued_at") or known_at_iso)
        expires_at = raw.get("expires_at")

        # Load persisted standalone returns if available for STRATEGY_BUDGET RunBundle
        ret_path_raw = p_info.get("returns_path")
        if ret_path_raw:
            r_path, r_err = _resolve_contained_path(pp_path.parent, str(ret_path_raw))
            if r_err is not None or r_path is None:
                err_msg = f"invalid returns_path {ret_path_raw!r}: {r_err}"
                if fail_on_invalid:
                    raise ValueError(f"Invalid returns artifact for {sid!r}: {err_msg}")
                skipped[sid] = [err_msg]
                continue
            if r_path.exists():
                try:
                    rdf = pd.read_parquet(r_path)
                except Exception as exc:
                    err_msg = f"unreadable returns parquet {r_path.name}: {exc}"
                    if fail_on_invalid:
                        raise ValueError(f"Invalid returns artifact for {sid!r}: {err_msg}") from exc
                    skipped[sid] = [err_msg]
                    continue
                ret_col = (
                    "net_return_2x"
                    if ("2x" in str(scenario_id).lower() and "net_return_2x" in rdf.columns)
                    else "net_return_1x"
                )
                if not rdf.empty and {"date", ret_col}.issubset(rdf.columns):
                    pnl_frames.append(
                        pd.DataFrame(
                            {
                                "strategy_id": sid,
                                "strategy_version": version,
                                "scenario_id": scenario_id,
                                "trade_date": normalize_date_series(rdf["date"], coerce=True),
                                "net_return": pd.to_numeric(rdf[ret_col], errors="coerce"),
                                "known_at": known_at_iso,
                            }
                        )
                    )

        role_entry: dict[str, Any] = {
            "strategy_id": sid,
            "eligibility_state": "ELIGIBLE",
            "intended_functions": q_funcs,
            "qualified_functions": q_funcs,
            "implementation_form": impl_form,
            "return_sources": [str(raw.get("track") or "low_freq")],
            "evidence_id": f"strategy_passport:{sid}:{preset}:{logic_sha[:12]}",
            "logic_status": "PASS",
            "empirical_status": "PASS",
            "limits": {"max_role_budget": round(effective_max_w, 6)},
        }
        if style_groups:
            role_entry["style_groups"] = style_groups
        role_rows.append(role_entry)

        bounds: dict[str, Any] = {
            "max_portfolio_weight": round(effective_max_w, 6),
            "base_currency": "CNY",
            "min_applicability": 0.0,
            "max_applicability": 1.0,
        }
        if max_cap_cny is not None and is_finite_number(max_cap_cny) and float(max_cap_cny) > 0.0:
            bounds["max_gross_capacity_cny"] = float(max_cap_cny)

        release_entry: dict[str, Any] = {
            "strategy_id": sid,
            "strategy_version": version,
            "model_sha256": logic_sha,
            "approval_state": approval_state,
            "approved_at": issued_at,
            "approved_horizons": horizons,
            "qualified_functions": q_funcs,
            "implementation_form": impl_form,
            "approved_bounds": bounds,
            "approved_presets": list(raw.get("approved_presets") or []),
            "weights_sha256": weights_sha or None,
            "degradation_conditions": [],
            "kill_conditions": [],
            "evidence_refs": [
                f"strategy_passport:{pp_path.name}",
                f"preset:{preset}",
                f"weights_sha256:{weights_sha}",
            ],
        }
        if expires_at:
            release_entry["expires_at"] = str(expires_at)
        release_rows.append(release_entry)

        runtime_specs[sid] = {
            "strategy_version": version,
            "family_id": family_id,
            "max_portfolio_weight": round(effective_max_w, 6),
            "card_sha256": logic_sha,
            "selected_preset": preset,
            "weights_sha256": weights_sha,
        }
        profile_rows.append(
            {
                "strategy_id": sid,
                "version": version,
                "family_id": family_id,
                "preset": preset,
                "allocation": 0.0,
                "run_state": "SHADOW",
                "enabled": True,
            }
        )
        seen_exported_sids.add(sid)
        exported.append(sid)

    if not exported:
        raise ValueError(f"No valid PASS strategy passports found in {p_dir}; skipped={skipped}")

    role_evidence_doc = {
        "schema_version": "role_evidence_set/1.0",
        "source_id": source_id,
        "source_version": source_version,
        "known_at": known_at_iso,
        "strategies": role_rows,
    }
    role_evidence_path = out_dir / "role_evidence.yaml"
    role_evidence_path.write_text(
        yaml.safe_dump(role_evidence_doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    strategy_release_doc = {
        "schema_version": "strategy_release/2.0",
        "source_id": source_id,
        "source_version": source_version,
        "known_at": known_at_iso,
        "releases": release_rows,
    }
    strategy_release_path = out_dir / "strategy_release.yaml"
    strategy_release_path.write_text(
        yaml.safe_dump(strategy_release_doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    base_profile_doc = {
        "schema_version": "saa_portfolio_profile/1.0",
        "run": {"source": source_id, "exported_at": known_at_iso},
        "strategies": profile_rows,
    }
    base_profile_path = out_dir / "base_profile.yaml"
    base_profile_path.write_text(
        yaml.safe_dump(base_profile_doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    specs_doc = {
        "schema_version": "runtime_specs/1.0",
        "source_id": source_id,
        "generated_at": known_at_iso,
        "specs": runtime_specs,
    }
    (run_bundle_dir / "runtime_specs.json").write_text(
        json.dumps(specs_doc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    if pnl_frames:
        pnl_all = pd.concat(pnl_frames, ignore_index=True)
        pnl_all["trade_date"] = normalize_date_series(pnl_all["trade_date"], coerce=True)
        pnl_all = pnl_all.dropna(subset=["trade_date"])
        pnl_all = pnl_all[pnl_all["net_return"].apply(is_finite_number)]
        pnl_all = pnl_all.sort_values(["strategy_id", "trade_date"]).drop_duplicates(
            subset=["trade_date", "strategy_id"], keep="last"
        )
        # Align to common trading calendar across exported strategies so FPE RunBundle is immediately runnable
        date_counts = pnl_all.groupby("trade_date")["strategy_id"].nunique()
        common_dates = date_counts[date_counts == pnl_all["strategy_id"].nunique()].index
        pnl_aligned = (
            pnl_all[pnl_all["trade_date"].isin(common_dates)]
            .sort_values(["trade_date", "strategy_id"])
            .reset_index(drop=True)
        )
        pnl_aligned.to_parquet(run_bundle_dir / "standalone_strategy_daily_pnl.parquet", index=False)

    return FpeExportBundle(
        output_dir=out_dir,
        role_evidence_path=role_evidence_path,
        strategy_release_path=strategy_release_path,
        base_profile_path=base_profile_path,
        run_bundle_dir=run_bundle_dir,
        exported_strategies=tuple(exported),
        skipped_strategies=skipped,
    )
