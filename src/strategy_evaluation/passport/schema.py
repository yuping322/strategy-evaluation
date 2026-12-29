"""Strategy & Portfolio Passport schemas and tamper-proof verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from strategy_evaluation._normalize import is_finite_number
from strategy_evaluation.contracts._json import loads_strict_json
from strategy_evaluation.contracts.protocol import compute_weights_sha256

STRATEGY_PASSPORT_SCHEMA = "strategy_passport/1.0"
PORTFOLIO_PASSPORT_SCHEMA = "portfolio_passport/1.0"


def compute_passport_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over passport fields excluding passport_sha256."""
    body = {k: v for k, v in payload.items() if k != "passport_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PresetEvaluationSummary:
    preset: str
    passed: bool
    weights_path: str | None
    weights_sha256: str | None
    fill_ratio_50w: float
    fill_ratio_100w: float
    excess_cagr_2x: float
    ann_turnover_1way: float
    nw_alpha_ann: float
    nw_tstat: float
    pbo_cscv: float
    dsr: float
    max_corr: float
    delta_sharpe_full: float
    delta_mdd_full: float
    delta_sharpe_fpe: float
    reasons: tuple[str, ...]
    soft_warnings: tuple[str, ...]
    returns_path: str | None = None
    returns_sha256: str | None = None
    delta_sharpe_recent: float | None = None
    replay_hold_days: int = 1
    replay_carry_forward: bool = False


@dataclass(frozen=True)
class StrategyPassport:
    schema_version: str
    mode: str  # "entrypoint" | "signals"
    verdict: str  # "PASS" | "PRELIMINARY" | "REJECT"
    strategy_id: str
    family_id: str
    track: str
    orthogonality_scope: str
    logic_sha256: str
    bundle_version: str
    manifest_commit: str | None
    trial_count: int
    approved_presets: tuple[str, ...]
    rejected_presets: dict[str, list[str]]
    preset_results: dict[str, dict[str, Any]]
    recommended_weight_range: tuple[float, float]
    soft_warnings: tuple[str, ...]
    reasons: tuple[str, ...]
    issued_at: str
    expires_at: str
    version: str = "1.0.0"
    max_portfolio_weight: float = 0.25
    qualified_functions: tuple[str, ...] = ("RETURN",)
    implementation_form: str = "STANDALONE"
    max_gross_capacity_cny: float | None = None
    style_groups: tuple[str, ...] = ()
    approved_horizons: tuple[str, ...] = ("5D", "20D")
    passport_sha256: str = ""
    history_start: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.history_start is None:
            d.pop("history_start")
        d["passport_sha256"] = compute_passport_sha256(d)
        return d

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8")
        return out


@dataclass(frozen=True)
class PortfolioPassport:
    schema_version: str
    verdict: str  # "PASS" | "REJECT"
    portfolio_id: str
    sleeves: list[dict[str, Any]]
    netting_policy: str
    overlay_caps: dict[str, Any]
    trial_count: int
    unnetted_ann_turnover: float
    netted_ann_turnover: float
    netting_savings_ratio: float
    fill_ratio_50w: float
    fill_ratio_100w: float
    excess_cagr_2x: float
    delta_sharpe_full: float
    delta_mdd_full: float
    delta_sharpe_fpe: float
    soft_warnings: tuple[str, ...]
    reasons: tuple[str, ...]
    issued_at: str
    expires_at: str
    version: str = "1.0.0"
    max_portfolio_weight: float = 0.25
    qualified_functions: tuple[str, ...] = ("RETURN",)
    implementation_form: str = "STANDALONE"
    max_gross_capacity_cny: float | None = None
    style_groups: tuple[str, ...] = ()
    approved_horizons: tuple[str, ...] = ("5D", "20D")
    passport_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passport_sha256"] = compute_passport_sha256(d)
        return d

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8")
        return out


@dataclass(frozen=True)
class PassportVerificationResult:
    valid: bool
    schema_version: str
    verdict: str
    errors: tuple[str, ...]


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _resolve_contained_path(base_dir: Path, raw_path: str) -> tuple[Path | None, str | None]:
    """Resolve raw_path strictly within base_dir, rejecting escapes, null bytes, and directory-self paths."""
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned:
        return None, f"PATH_TRAVERSAL: invalid empty or null-byte path {raw_path!r}"
    p = Path(cleaned)
    base_res = base_dir.resolve()
    resolved = p.resolve() if p.is_absolute() else (base_res / p).resolve()
    try:
        rel = resolved.relative_to(base_res)
    except ValueError:
        return None, f"PATH_TRAVERSAL: path {raw_path!r} escapes passport directory"
    if str(rel) in ("", "."):
        return None, f"PATH_TRAVERSAL: path {raw_path!r} resolves to base directory itself"
    return resolved, None


def verify_strategy_passport(
    passport_path: str | Path,
    *,
    verify_weights: bool = True,
    now: datetime | None = None,
    expected_logic_sha256: str | None = None,
) -> PassportVerificationResult:
    p = Path(passport_path)
    try:
        raw = loads_strict_json(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        return PassportVerificationResult(
            valid=False, schema_version="", verdict="INVALID", errors=(f"malformed passport JSON: {exc}",)
        )
    if not isinstance(raw, dict):
        return PassportVerificationResult(
            valid=False,
            schema_version="",
            verdict="INVALID",
            errors=(f"passport JSON root must be an object, got {type(raw).__name__}",),
        )
    errs: list[str] = []
    schema = str(raw.get("schema_version", ""))
    verdict = str(raw.get("verdict", ""))
    if schema != STRATEGY_PASSPORT_SCHEMA:
        errs.append(f"unexpected schema_version={schema!r}")
    if verdict != "PASS":
        errs.append(f"passport verdict is {verdict!r} (must be 'PASS' for admission)")
    if raw.get("mode") != "entrypoint":
        errs.append(f"passport mode is {raw.get('mode')!r} (only 'entrypoint' may grant PASS)")
    if "history_start" in raw:
        start = raw["history_start"]
        try:
            if not isinstance(start, str) or date.fromisoformat(start).isoformat() != start:
                raise ValueError
        except ValueError:
            errs.append("history_start must be a calendar date in YYYY-MM-DD format")
    for req_field in ("strategy_id", "family_id", "track", "logic_sha256"):
        req_val = raw.get(req_field)
        if not isinstance(req_val, str) or not req_val.strip():
            errs.append(f"PASSPORT_MISSING_FIELD: missing or blank required field {req_field!r}")
    if expected_logic_sha256 is not None:
        actual_logic_sha = str(raw.get("logic_sha256") or "")
        if actual_logic_sha != expected_logic_sha256:
            errs.append(
                f"PASSPORT_LOGIC_MISMATCH: logic_sha256 mismatch "
                f"(passport={actual_logic_sha[:12]}, expected={expected_logic_sha256[:12]})"
            )

    declared_sha = str(raw.get("passport_sha256") or "")
    if not declared_sha:
        errs.append("PASSPORT_TAMPERED: missing required passport_sha256 integrity digest")
    else:
        actual_pp_sha = compute_passport_sha256(raw)
        if declared_sha != actual_pp_sha:
            errs.append(
                f"PASSPORT_TAMPERED: passport_sha256 mismatch "
                f"(expected {declared_sha[:12]}, got {actual_pp_sha[:12]})"
            )

    raw_reasons = raw.get("reasons")
    if raw_reasons is not None and (not isinstance(raw_reasons, list) or len(raw_reasons) > 0):
        errs.append("PASSPORT_INCONSISTENT: PASS passport contains non-empty or non-list rejection reasons")

    raw_mpw = raw.get("max_portfolio_weight")
    if raw_mpw is not None and (not is_finite_number(raw_mpw) or not (0.0 < float(raw_mpw) <= 1.0)):
        errs.append(f"PASSPORT_INCONSISTENT: invalid max_portfolio_weight={raw_mpw!r}")

    raw_cap = raw.get("max_gross_capacity_cny")
    if raw_cap is not None and (not is_finite_number(raw_cap) or float(raw_cap) <= 0.0):
        errs.append(f"PASSPORT_INCONSISTENT: invalid max_gross_capacity_cny={raw_cap!r}")

    approved_presets = raw.get("approved_presets")
    if not isinstance(approved_presets, list) or not approved_presets:
        errs.append("passport has no approved_presets")
    elif len(approved_presets) > 3:
        errs.append(f"PASSPORT_INCONSISTENT: approved_presets exceeds MAX_PRESETS=3 ({len(approved_presets)})")

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    exp = raw.get("expires_at")
    exp_dt: datetime | None = None
    if not exp:
        errs.append("passport missing required expires_at")
    else:
        try:
            exp_dt = _parse_iso(str(exp))
            if exp_dt < ref_now:
                errs.append(f"passport expired at {exp}")
        except ValueError:
            errs.append(f"passport has malformed expires_at={exp!r}")

    issued = raw.get("issued_at")
    if not isinstance(issued, str) or not issued.strip():
        errs.append("PASSPORT_MISSING_FIELD: missing required issued_at")
    else:
        try:
            issued_dt = _parse_iso(issued)
            if issued_dt > ref_now + timedelta(days=1):
                errs.append(f"PASSPORT_INCONSISTENT: future-dated issued_at ({issued}) > now")
            if exp_dt is not None and issued_dt > exp_dt:
                errs.append(f"PASSPORT_INCONSISTENT: issued_at ({issued}) > expires_at ({exp})")
        except ValueError:
            errs.append(f"passport has malformed issued_at={issued!r}")

    raw_pr = raw.get("preset_results")
    if raw_pr is None:
        preset_results: dict[str, Any] = {}
    elif not isinstance(raw_pr, dict):
        errs.append(f"PASSPORT_INCONSISTENT: preset_results must be a dict, got {type(raw_pr).__name__}")
        preset_results = {}
    else:
        preset_results = raw_pr
    raw_rej = raw.get("rejected_presets")
    if raw_rej is not None and not isinstance(raw_rej, dict):
        errs.append(f"PASSPORT_INCONSISTENT: rejected_presets must be a dict, got {type(raw_rej).__name__}")
        rejected_keys: set[str] = set()
    else:
        rejected_keys = set(raw_rej.keys()) if isinstance(raw_rej, dict) else set()

    if isinstance(approved_presets, list):
        seen_presets: set[str] = set()
        for preset in approved_presets:
            if not isinstance(preset, str) or not preset.strip():
                errs.append(f"PASSPORT_INCONSISTENT: invalid approved_presets entry {preset!r}")
                continue
            if preset in seen_presets:
                errs.append(f"PASSPORT_INCONSISTENT: duplicate approved preset {preset!r}")
                continue
            seen_presets.add(preset)
            if preset in rejected_keys:
                errs.append(f"PASSPORT_INCONSISTENT: preset {preset!r} listed in both approved_presets and rejected_presets")
            info = preset_results.get(preset)
            if not isinstance(info, dict):
                errs.append(f"PASSPORT_INCONSISTENT: approved preset {preset!r} missing from preset_results")
                continue
            if info.get("passed") is not True:
                errs.append(f"PASSPORT_INCONSISTENT: approved preset {preset!r} has passed={info.get('passed')!r}")
            declared_preset_name = info.get("preset")
            if declared_preset_name is not None and declared_preset_name != preset:
                errs.append(
                    f"PASSPORT_INCONSISTENT: preset_results[{preset!r}].preset={declared_preset_name!r} mismatch"
                )
            p_reasons = info.get("reasons")
            if p_reasons is not None and (not isinstance(p_reasons, list) or len(p_reasons) > 0):
                errs.append(
                    f"PASSPORT_INCONSISTENT: approved preset {preset!r} contains non-empty or non-list reasons"
                )
            for m_key in (
                "fill_ratio_50w",
                "fill_ratio_100w",
                "excess_cagr_2x",
                "ann_turnover_1way",
                "nw_alpha_ann",
                "nw_tstat",
                "pbo_cscv",
                "dsr",
                "max_corr",
                "delta_sharpe_full",
                "delta_mdd_full",
                "delta_sharpe_fpe",
            ):
                if m_key in info and not is_finite_number(info[m_key]):
                    errs.append(
                        f"PASSPORT_INCONSISTENT: approved preset {preset!r} has non-finite {m_key}={info[m_key]!r}"
                    )

    if verify_weights and isinstance(approved_presets, list):
        has_prior_errs = len(errs) > 0
        for preset in approved_presets:
            if not isinstance(preset, str) or not preset.strip():
                continue
            info = preset_results.get(preset) or {}
            if not isinstance(info, dict):
                continue
            w_path = info.get("weights_path")
            expected_sha = info.get("weights_sha256")
            if w_path:
                wp, wp_err = _resolve_contained_path(p.parent, str(w_path))
                if wp_err is not None or wp is None:
                    errs.append(f"approved preset {preset!r}: {wp_err}")
                    continue
            else:
                wp = None
            r_path = info.get("returns_path")
            expected_r_sha = info.get("returns_sha256")
            rp: Path | None = None
            if r_path:
                rp, rp_err = _resolve_contained_path(p.parent, str(r_path))
                if rp_err is not None or rp is None:
                    errs.append(f"approved preset {preset!r}: {rp_err}")
                    rp = None
            if has_prior_errs:
                continue
            if not w_path or not isinstance(expected_sha, str) or not expected_sha.strip() or wp is None:
                errs.append(f"approved preset {preset!r} missing or invalid weights_path/weights_sha256")
                continue
            if not wp.is_file():
                errs.append(f"approved preset {preset!r} weights file not found: {wp}")
                continue
            try:
                df = pd.read_parquet(wp)
                actual_sha = compute_weights_sha256(df)
            except Exception as exc:
                errs.append(f"WEIGHTS_CORRUPTED: preset {preset!r} unreadable parquet ({exc})")
                continue
            if actual_sha != expected_sha:
                errs.append(
                    f"WEIGHTS_TAMPERED: preset {preset!r} sha256 mismatch "
                    f"(expected {expected_sha[:12]}, got {actual_sha[:12]})"
                )
            if r_path or expected_r_sha is not None:
                if not r_path or not isinstance(expected_r_sha, str) or not expected_r_sha.strip():
                    errs.append(f"approved preset {preset!r} has incomplete or invalid returns_path/returns_sha256")
                elif rp is not None:
                    if not rp.is_file():
                        errs.append(f"approved preset {preset!r} returns file not found: {rp}")
                    else:
                        try:
                            actual_r_sha = hashlib.sha256(rp.read_bytes()).hexdigest()
                        except OSError as exc:
                            errs.append(f"RETURNS_CORRUPTED: preset {preset!r} unreadable returns file ({exc})")
                            continue
                        if actual_r_sha != expected_r_sha:
                            errs.append(
                                f"RETURNS_TAMPERED: preset {preset!r} sha256 mismatch "
                                f"(expected {expected_r_sha[:12]}, got {actual_r_sha[:12]})"
                            )

    return PassportVerificationResult(
        valid=len(errs) == 0,
        schema_version=schema,
        verdict=verdict,
        errors=tuple(errs),
    )


def verify_portfolio_passport(
    passport_path: str | Path,
    *,
    now: datetime | None = None,
) -> PassportVerificationResult:
    p = Path(passport_path)
    try:
        raw = loads_strict_json(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        return PassportVerificationResult(
            valid=False, schema_version="", verdict="INVALID", errors=(f"malformed portfolio passport JSON: {exc}",)
        )
    if not isinstance(raw, dict):
        return PassportVerificationResult(
            valid=False,
            schema_version="",
            verdict="INVALID",
            errors=(f"portfolio passport JSON root must be an object, got {type(raw).__name__}",),
        )
    errs: list[str] = []
    schema = str(raw.get("schema_version", ""))
    verdict = str(raw.get("verdict", ""))
    if schema != PORTFOLIO_PASSPORT_SCHEMA:
        errs.append(f"unexpected schema_version={schema!r}")
    if verdict != "PASS":
        errs.append(f"portfolio passport verdict is {verdict!r} (must be 'PASS')")
    raw_pid = raw.get("portfolio_id")
    if not isinstance(raw_pid, str) or not raw_pid.strip():
        errs.append("PASSPORT_MISSING_FIELD: missing or blank required portfolio_id")
    raw_sleeves = raw.get("sleeves")
    if not isinstance(raw_sleeves, list) or len(raw_sleeves) == 0:
        errs.append("portfolio passport has empty or non-list sleeves")
    else:
        tot_sl_w = 0.0
        seen_sleeves: set[tuple[str, str]] = set()
        for idx_s, sl in enumerate(raw_sleeves):
            if not isinstance(sl, dict):
                errs.append(f"PASSPORT_INCONSISTENT: sleeve[{idx_s}] must be an object")
                continue
            sl_sid = str(sl.get("strategy_id") or "").strip()
            sl_preset = str(sl.get("preset") or "").strip()
            if not sl_sid:
                errs.append(f"PASSPORT_INCONSISTENT: sleeve[{idx_s}] missing strategy_id")
            if not sl_preset:
                errs.append(f"PASSPORT_INCONSISTENT: sleeve[{idx_s}] missing preset")
            if sl_sid and sl_preset:
                if (sl_sid, sl_preset) in seen_sleeves:
                    errs.append(
                        f"PASSPORT_INCONSISTENT: duplicate sleeve ({sl_sid!r}, {sl_preset!r})"
                    )
                seen_sleeves.add((sl_sid, sl_preset))
            w_val = sl.get("weight")
            if w_val is None or not is_finite_number(w_val) or float(w_val) <= 0.0:
                errs.append(f"PASSPORT_INCONSISTENT: sleeve[{idx_s}] invalid weight={w_val!r}")
            else:
                tot_sl_w += float(w_val)
        if tot_sl_w <= 0.0 or tot_sl_w > 1.0 + 1e-6:
            errs.append(f"PASSPORT_INCONSISTENT: portfolio sleeve weights sum={tot_sl_w:.4f} outside (0, 1]")

    net_pol = raw.get("netting_policy")
    if net_pol not in ("weighted_sum", "max_cap"):
        errs.append(f"PASSPORT_INCONSISTENT: invalid netting_policy={net_pol!r}")

    ov_caps = raw.get("overlay_caps")
    if ov_caps is not None and not isinstance(ov_caps, dict):
        errs.append(f"PASSPORT_INCONSISTENT: overlay_caps must be a dict, got {type(ov_caps).__name__}")
    elif isinstance(ov_caps, dict):
        for cap_k in ("max_single_stock_weight", "max_industry_weight"):
            if cap_k in ov_caps and ov_caps[cap_k] is not None:
                if not is_finite_number(ov_caps[cap_k]) or not (0.0 < float(ov_caps[cap_k]) <= 1.0):
                    errs.append(f"PASSPORT_INCONSISTENT: invalid overlay_caps.{cap_k}={ov_caps[cap_k]!r}")

    declared_sha = str(raw.get("passport_sha256") or "")
    if not declared_sha:
        errs.append("PASSPORT_TAMPERED: missing required passport_sha256 integrity digest")
    else:
        actual_pp_sha = compute_passport_sha256(raw)
        if declared_sha != actual_pp_sha:
            errs.append(
                f"PASSPORT_TAMPERED: passport_sha256 mismatch "
                f"(expected {declared_sha[:12]}, got {actual_pp_sha[:12]})"
            )

    raw_reasons = raw.get("reasons")
    if raw_reasons is not None and (not isinstance(raw_reasons, list) or len(raw_reasons) > 0):
        errs.append("PASSPORT_INCONSISTENT: PASS portfolio passport contains non-empty or non-list rejection reasons")

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    exp = raw.get("expires_at")
    exp_dt: datetime | None = None
    if not exp:
        errs.append("portfolio passport missing required expires_at")
    else:
        try:
            exp_dt = _parse_iso(str(exp))
            if exp_dt < ref_now:
                errs.append(f"portfolio passport expired at {exp}")
        except ValueError:
            errs.append(f"portfolio passport has malformed expires_at={exp!r}")

    issued = raw.get("issued_at")
    if not isinstance(issued, str) or not issued.strip():
        errs.append("PASSPORT_MISSING_FIELD: missing required issued_at")
    else:
        try:
            issued_dt = _parse_iso(issued)
            if issued_dt > ref_now + timedelta(days=1):
                errs.append(f"PASSPORT_INCONSISTENT: future-dated issued_at ({issued}) > now")
            if exp_dt is not None and issued_dt > exp_dt:
                errs.append(f"PASSPORT_INCONSISTENT: issued_at ({issued}) > expires_at ({exp})")
        except ValueError:
            errs.append(f"portfolio passport has malformed issued_at={issued!r}")

    return PassportVerificationResult(
        valid=len(errs) == 0,
        schema_version=schema,
        verdict=verdict,
        errors=tuple(errs),
    )
