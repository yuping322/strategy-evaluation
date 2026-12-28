"""Persistent JSONL TrialLedger to prevent silent trial-count resets and family-ID hopping in DSR/PBO."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from strategy_evaluation._normalize import finite_float_or, sanitize_json_value
from strategy_evaluation.contracts._json import loads_strict_json

ALLOWED_LEDGER_SCOPES = ("strategy", "portfolio")


@dataclass(frozen=True)
class TrialRecord:
    timestamp: str
    scope: str  # "strategy" | "portfolio"
    family_id: str
    subject_id: str
    preset_or_profile: str
    verdict: str
    sharpe: float
    meta: dict[str, Any]


class TrialLedger:
    """Append-only JSONL ledger tracking historical evaluation trials."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_records(self, *, scope: str | None = None, family_id: str | None = None) -> list[TrialRecord]:
        if scope is not None and scope not in ALLOWED_LEDGER_SCOPES:
            raise ValueError(f"TrialLedger scope must be in {ALLOWED_LEDGER_SCOPES}, got {scope!r}")
        if not self.path.exists():
            return []
        out: list[TrialRecord] = []
        for lineno, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = loads_strict_json(line)
            except (json.JSONDecodeError, ValueError):
                warnings.warn(
                    f"Skipping malformed JSONL line {lineno} in {self.path}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            if not isinstance(raw, dict):
                warnings.warn(
                    f"Skipping non-object JSONL line {lineno} in {self.path}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            if scope is not None and raw.get("scope") != scope:
                continue
            if family_id is not None and raw.get("family_id") != family_id:
                continue
            raw_sr = raw.get("sharpe", 0.0)
            try:
                sr_val = 0.0 if (raw_sr is None or isinstance(raw_sr, bool)) else float(raw_sr)
                if not math.isfinite(sr_val):
                    sr_val = 0.0
            except (TypeError, ValueError):
                sr_val = 0.0
            raw_meta = raw.get("meta")
            meta_val = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            out.append(
                TrialRecord(
                    timestamp=str(raw.get("timestamp", "")),
                    scope=str(raw.get("scope", "strategy")),
                    family_id=str(raw.get("family_id", "")),
                    subject_id=str(raw.get("subject_id", "")),
                    preset_or_profile=str(raw.get("preset_or_profile", "")),
                    verdict=str(raw.get("verdict", "")),
                    sharpe=sr_val,
                    meta=meta_val,
                )
            )
        return out

    def count_trials(self, *, scope: str, family_id: str) -> int:
        return len(self.load_records(scope=scope, family_id=family_id))

    def count_global_trials(self, *, scope: str) -> int:
        """Count all historical trials in this scope across all family_ids (blocks family-ID hopping)."""
        return len(self.load_records(scope=scope, family_id=None))

    def record(
        self,
        *,
        scope: str,
        family_id: str,
        subject_id: str,
        preset_or_profile: str,
        verdict: str,
        sharpe: float,
        meta: dict[str, Any] | None = None,
    ) -> TrialRecord:
        if scope not in ALLOWED_LEDGER_SCOPES:
            raise ValueError(f"TrialLedger scope must be in {ALLOWED_LEDGER_SCOPES}, got {scope!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = TrialRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            scope=scope,
            family_id=family_id,
            subject_id=subject_id,
            preset_or_profile=preset_or_profile,
            verdict=verdict,
            sharpe=finite_float_or(sharpe, 0.0),
            meta=sanitize_json_value(dict(meta or {})),
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False, default=str, allow_nan=False) + "\n")
        return rec
