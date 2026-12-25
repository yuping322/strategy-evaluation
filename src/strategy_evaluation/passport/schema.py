"""Strategy & Portfolio Passport schemas and tamper-proof verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from strategy_evaluation.contracts._json import loads_strict_json
from strategy_evaluation.contracts.protocol import compute_weights_sha256

STRATEGY_PASSPORT_SCHEMA = "strategy_passport/1.0"
PORTFOLIO_PASSPORT_SCHEMA = "portfolio_passport/1.0"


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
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
    p = Path(raw_path)
    if p.is_absolute():
        return p, None
    base_res = base_dir.resolve()
    resolved = (base_res / p).resolve()
    try:
        resolved.relative_to(base_res)
    except ValueError:
        return None, f"PATH_TRAVERSAL: relative path {raw_path!r} escapes passport directory"
    return resolved, None


def verify_strategy_passport(
    passport_path: str | Path,
    *,
    verify_weights: bool = True,
    now: datetime | None = None,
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
    approved_presets = raw.get("approved_presets")
    if not isinstance(approved_presets, list) or not approved_presets:
        errs.append("passport has no approved_presets")

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    exp = raw.get("expires_at")
    if not exp:
        errs.append("passport missing required expires_at")
    else:
        try:
            if _parse_iso(str(exp)) < ref_now:
                errs.append(f"passport expired at {exp}")
        except ValueError:
            errs.append(f"passport has malformed expires_at={exp!r}")

    if verify_weights and not errs:
        preset_results = raw.get("preset_results") or {}
        for preset in raw.get("approved_presets") or []:
            info = preset_results.get(preset) or {}
            w_path = info.get("weights_path")
            expected_sha = info.get("weights_sha256")
            if not w_path or not expected_sha:
                errs.append(f"approved preset {preset!r} missing weights_path or weights_sha256")
                continue
            wp, wp_err = _resolve_contained_path(p.parent, str(w_path))
            if wp_err is not None or wp is None:
                errs.append(f"approved preset {preset!r}: {wp_err}")
                continue
            if not wp.exists():
                errs.append(f"approved preset {preset!r} weights file not found: {wp}")
                continue
            df = pd.read_parquet(wp)
            actual_sha = compute_weights_sha256(df)
            if actual_sha != expected_sha:
                errs.append(
                    f"WEIGHTS_TAMPERED: preset {preset!r} sha256 mismatch "
                    f"(expected {expected_sha[:12]}, got {actual_sha[:12]})"
                )
            r_path = info.get("returns_path")
            expected_r_sha = info.get("returns_sha256")
            if r_path or expected_r_sha:
                if not r_path or not expected_r_sha:
                    errs.append(f"approved preset {preset!r} has incomplete returns_path/returns_sha256")
                else:
                    rp, rp_err = _resolve_contained_path(p.parent, str(r_path))
                    if rp_err is not None or rp is None:
                        errs.append(f"approved preset {preset!r}: {rp_err}")
                    elif not rp.exists():
                        errs.append(f"approved preset {preset!r} returns file not found: {rp}")
                    else:
                        actual_r_sha = hashlib.sha256(rp.read_bytes()).hexdigest()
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
    if not raw.get("sleeves"):
        errs.append("portfolio passport has empty sleeves list")

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    exp = raw.get("expires_at")
    if not exp:
        errs.append("portfolio passport missing required expires_at")
    else:
        try:
            if _parse_iso(str(exp)) < ref_now:
                errs.append(f"portfolio passport expired at {exp}")
        except ValueError:
            errs.append(f"portfolio passport has malformed expires_at={exp!r}")

    return PassportVerificationResult(
        valid=len(errs) == 0,
        schema_version=schema,
        verdict=verdict,
        errors=tuple(errs),
    )
