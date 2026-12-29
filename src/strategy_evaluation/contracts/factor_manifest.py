"""Factor manifest loader & validator bridging factor-evaluation -> strategy-evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from strategy_evaluation.contracts._json import loads_strict_json
from strategy_evaluation.contracts.card import StrategyCard

ALLOWED_ROUTES = ("MAIN_POOL", "GATE_ONLY", "ENTRY_OVERLAY", "REGIME_SCOPED", "CONDITIONAL_REGIME")
ALLOWED_SCHEMA_VERSIONS = ("factor_manifest/1.0", "factor_manifest/1.1")


def compute_manifest_sha256(raw: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over manifest payload excluding manifest_sha256."""
    payload = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AdmittedFactorEntry:
    factor_id: str
    route: str
    direction: int
    best_horizon: int
    gate6_pass: bool = False
    valid_regime: str | None = None
    eval_window_days: int | None = None
    icir: float | None = None
    q_value: float | None = None
    gate7_retention: float | None = None
    target_regimes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FactorManifest:
    schema_version: str
    factor_compute_commit: str
    factor_evaluation_commit: str
    generated_at: str
    factors: dict[str, AdmittedFactorEntry]
    manifest_sha256: str = ""
    eval_universe: str = ""
    source_repo: str = ""


@dataclass(frozen=True)
class ManifestValidationResult:
    passed: bool
    reasons: tuple[str, ...]
    manifest_commit: str | None = None


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Manifest numeric field must not be bool, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Manifest numeric field must be finite, got {val!r}")
    return f


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Manifest integer field must not be bool, got {val!r}")
    if isinstance(val, float) and (not math.isfinite(val) or int(val) != val):
        raise ValueError(f"Manifest integer field must be an exact integer, got {val!r}")
    return int(val)


def _manifest_origin_errors(raw: Mapping[str, Any]) -> list[str]:
    """Check provenance independently of content integrity, including legacy short SHAs."""
    errors: list[str] = []
    for key in ("factor_compute_commit", "factor_evaluation_commit"):
        value = raw.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", value) or not value.strip("0"):
            errors.append(f"{key} must be a nonzero Git commit (7-40 hexadecimal characters)")
    stamp = raw.get("generated_at")
    try:
        if not isinstance(stamp, str) or "T" not in stamp:
            raise ValueError
        parsed = datetime.fromisoformat(stamp.removesuffix("Z") + ("+00:00" if stamp.endswith("Z") else ""))
        if parsed.utcoffset() is None:
            raise ValueError
    except ValueError:
        errors.append("generated_at must be an ISO 8601 timestamp with a UTC offset")
    return errors


def load_factor_manifest(
    source: str | Path | dict[str, Any], *, require_sha256: bool | None = None
) -> FactorManifest:
    if isinstance(source, (str, Path)):
        raw = loads_strict_json(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        raw = source
    else:
        raise TypeError(f"Unsupported manifest source: {type(source)!r}")

    if not isinstance(raw, dict):
        raise ValueError(f"Manifest root must be a JSON object, got {type(raw).__name__}")

    schema_version = str(raw.get("schema_version", ""))
    if schema_version not in ALLOWED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported manifest schema_version={schema_version!r}; "
            f"allowed={ALLOWED_SCHEMA_VERSIONS}"
        )

    declared_sha = str(raw.get("manifest_sha256", "") or "")
    if declared_sha:
        actual_sha = compute_manifest_sha256(raw)
        if declared_sha != actual_sha:
            raise ValueError(
                f"Manifest tamper detected: manifest_sha256={declared_sha!r} != actual={actual_sha!r}"
            )

    raw_factors = raw.get("factors")
    if raw_factors is None:
        raw_factors = {}
    if not isinstance(raw_factors, dict):
        raise ValueError(f"Manifest 'factors' must be a dict, got {type(raw_factors).__name__}")

    factors: dict[str, AdmittedFactorEntry] = {}
    for fid, info in raw_factors.items():
        if not isinstance(info, dict):
            raise ValueError(f"Manifest factor entry {fid!r} must be a dict")
        if "route" not in info or not isinstance(info["route"], str) or not info["route"]:
            raise ValueError(f"Manifest factor entry {fid!r} missing required non-empty 'route'")
        raw_dir = info.get("direction")
        if type(raw_dir) is not int or raw_dir not in (-1, 1):
            raise ValueError(
                f"Manifest factor entry {fid!r} has invalid direction={raw_dir!r}; expected 1 or -1"
            )
        raw_h = info.get("best_horizon")
        if isinstance(raw_h, bool) or not isinstance(raw_h, int) or raw_h < 1:
            raise ValueError(
                f"Manifest factor entry {fid!r} has invalid best_horizon={raw_h!r}; expected int >= 1"
            )
        raw_g6 = info.get("gate6_pass")
        if not isinstance(raw_g6, bool):
            raise ValueError(
                f"Manifest factor entry {fid!r} has non-bool gate6_pass={raw_g6!r}"
            )

        if "eval_window_days" in info:
            days = info["eval_window_days"]
            if isinstance(days, bool):
                raise ValueError("eval_window_days must not be bool")
            if type(days) is not int or days < 1:
                raise ValueError(f"Factor {fid!r} requires positive exact integer eval_window_days")
        if info["route"] == "REGIME_SCOPED" or "valid_regime" in info:
            label = info.get("valid_regime")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Factor {fid!r} requires non-empty valid_regime")
        targets = info.get("target_regimes", [])
        if (
            not isinstance(targets, list)
            or (info["route"] == "CONDITIONAL_REGIME" and not targets)
            or any(not isinstance(item, str) or not item.strip() for item in targets)
        ):
            raise ValueError(f"Invalid target_regimes for factor {fid!r}")
        factors[str(fid)] = AdmittedFactorEntry(
            factor_id=str(fid),
            route=str(info["route"]),
            direction=int(raw_dir),
            best_horizon=int(raw_h),
            gate6_pass=bool(raw_g6),
            target_regimes=tuple(item.strip() for item in targets),
            valid_regime=str(info["valid_regime"]) if info.get("valid_regime") is not None else None,
            eval_window_days=_opt_int(info.get("eval_window_days")),
            icir=_opt_float(info.get("icir")),
            q_value=_opt_float(info.get("q_value")),
            gate7_retention=_opt_float(info.get("gate7_retention")),
        )

    if not isinstance(raw.get("factor_evaluation_commit", ""), str):
        raise ValueError("factor_evaluation_commit must be a string")
    manifest = FactorManifest(
        schema_version=schema_version,
        factor_compute_commit=str(raw.get("factor_compute_commit", "")),
        factor_evaluation_commit=str(raw.get("factor_evaluation_commit", "")),
        generated_at=str(raw.get("generated_at", "")),
        factors=factors,
        manifest_sha256=declared_sha,
        eval_universe=str(raw.get("eval_universe", "")),
        source_repo=str(raw.get("source_repo", "")),
    )
    if require_sha256 is not None and not isinstance(require_sha256, bool):
        raise TypeError("require_sha256 must be a bool or None")
    if require_sha256 is None:
        require_sha256 = schema_version == "factor_manifest/1.1"
    if require_sha256 and not declared_sha:
        raise ValueError("Manifest missing required manifest_sha256 digest")
    if origin_errors := _manifest_origin_errors(raw):
        raise ValueError("Invalid manifest provenance: " + ", ".join(origin_errors))
    return manifest


def validate_card_against_manifest(
    card: StrategyCard,
    manifest: FactorManifest | None,
) -> ManifestValidationResult:
    """Verify card.factor_deps against factor-evaluation admitted manifest."""
    if card.signal_origin == "non_factor":
        return ManifestValidationResult(
            passed=True,
            reasons=(),
            manifest_commit=manifest.factor_evaluation_commit if manifest else None,
        )

    if manifest is None:
        return ManifestValidationResult(
            passed=False,
            reasons=(
                "signal_origin='factor' requires admitted_factors_manifest.json from factor-evaluation",
            ),
        )

    reasons: list[str] = []
    if not card.factor_deps:
        reasons.append("signal_origin='factor' requires non-empty factor_deps")
    if not manifest.factor_evaluation_commit.strip():
        reasons.append("Factor strategy requires a non-empty factor_evaluation_commit")
    for dep in card.factor_deps:
        entry = manifest.factors.get(dep.factor_id)
        if entry is None:
            reasons.append(
                f"factor_id={dep.factor_id!r} not found in admitted_factors_manifest.json"
            )
            continue
        if entry.route == "REGIME_SCOPED" and dep.usage == "primary":
            reasons.append(f"factor_id={dep.factor_id!r} REGIME_SCOPED is historical only")
            continue
        if entry.route == "CONDITIONAL_REGIME" and not entry.target_regimes:
            reasons.append(f"factor_id={dep.factor_id!r} has no target_regimes")
            continue
        if entry.route not in ALLOWED_ROUTES:
            reasons.append(f"factor_id={dep.factor_id!r} has invalid route={entry.route!r}")
            continue

        if entry.route == "GATE_ONLY":
            if dep.usage == "primary":
                reasons.append(
                    f"factor_id={dep.factor_id!r} is GATE_ONLY and cannot be used as usage='primary'"
                )
            continue

        if entry.route == "ENTRY_OVERLAY":
            if dep.usage == "primary":
                reasons.append(
                    f"factor_id={dep.factor_id!r} is ENTRY_OVERLAY and cannot be used as usage='primary'"
                )
            continue

        # MAIN_POOL and any primary factor require Gate 6.
        if (entry.route == "MAIN_POOL" or dep.usage == "primary") and not entry.gate6_pass:
            reasons.append(f"factor_id={dep.factor_id!r} did not pass factor-evaluation Gate 6")

    return ManifestValidationResult(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        manifest_commit=manifest.factor_evaluation_commit.strip() or None,
    )
