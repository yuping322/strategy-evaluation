"""Factor manifest loader & validator bridging factor-evaluation -> strategy-evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strategy_evaluation.contracts.card import StrategyCard

ALLOWED_ROUTES = ("MAIN_POOL", "GATE_ONLY")


@dataclass(frozen=True)
class AdmittedFactorEntry:
    factor_id: str
    route: str
    direction: int
    best_horizon: int
    gate6_pass: bool = True


@dataclass(frozen=True)
class FactorManifest:
    schema_version: str
    factor_compute_commit: str
    factor_evaluation_commit: str
    generated_at: str
    factors: dict[str, AdmittedFactorEntry]


@dataclass(frozen=True)
class ManifestValidationResult:
    passed: bool
    reasons: tuple[str, ...]
    manifest_commit: str | None = None


def load_factor_manifest(source: str | Path | dict[str, Any]) -> FactorManifest:
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        raw = source
    else:
        raise TypeError(f"Unsupported manifest source: {type(source)!r}")

    factors: dict[str, AdmittedFactorEntry] = {}
    for fid, info in (raw.get("factors") or {}).items():
        factors[str(fid)] = AdmittedFactorEntry(
            factor_id=str(fid),
            route=str(info.get("route", "MAIN_POOL")),
            direction=int(info.get("direction", 1)),
            best_horizon=int(info.get("best_horizon", 20)),
            gate6_pass=bool(info.get("gate6_pass", True)),
        )
    return FactorManifest(
        schema_version=str(raw.get("schema_version", "factor_manifest/1.0")),
        factor_compute_commit=str(raw.get("factor_compute_commit", "")),
        factor_evaluation_commit=str(raw.get("factor_evaluation_commit", "")),
        generated_at=str(raw.get("generated_at", "")),
        factors=factors,
    )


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
    for dep in card.factor_deps:
        entry = manifest.factors.get(dep.factor_id)
        if entry is None:
            reasons.append(
                f"factor_id={dep.factor_id!r} not found in admitted_factors_manifest.json"
            )
            continue
        if entry.route not in ALLOWED_ROUTES:
            reasons.append(f"factor_id={dep.factor_id!r} has invalid route={entry.route!r}")
            continue
        if not entry.gate6_pass:
            reasons.append(f"factor_id={dep.factor_id!r} did not pass factor-evaluation Gate 6")
        if entry.route == "GATE_ONLY" and dep.usage == "primary":
            reasons.append(
                f"factor_id={dep.factor_id!r} is GATE_ONLY and cannot be used as usage='primary'"
            )

    return ManifestValidationResult(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        manifest_commit=manifest.factor_evaluation_commit or manifest.factor_compute_commit,
    )
