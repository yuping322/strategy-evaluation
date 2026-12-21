"""Unified StrategyCard schema and AST-normalized logic hashing."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ALLOWED_TRACKS = ("low_freq", "mid_freq", "event_pulse")
ALLOWED_EXECUTION_TIMINGS = (
    "t_close_to_t1_open",
    "t_close_to_t1_vwap",
    "t1_premarket_0915",
)
ALLOWED_REBALANCE_TYPES = ("periodic", "event")
ALLOWED_SIGNAL_ORIGINS = ("factor", "non_factor")
ALLOWED_FACTOR_USAGES = ("primary", "gate")
MAX_PRESETS = 3


@dataclass(frozen=True)
class FactorDependency:
    factor_id: str
    usage: str = "primary"  # "primary" or "gate"

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not self.factor_id or not isinstance(self.factor_id, str):
            errs.append("factor_deps entry missing non-empty factor_id")
        if self.usage not in ALLOWED_FACTOR_USAGES:
            errs.append(
                f"factor_deps[{self.factor_id}] invalid usage={self.usage!r}; "
                f"allowed={ALLOWED_FACTOR_USAGES}"
            )
        return errs


@dataclass(frozen=True)
class PresetSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    tranche_divisor: int | None = None
    description: str = ""

    def validate(self, rebalance_type: str) -> list[str]:
        errs: list[str] = []
        if not self.name or not isinstance(self.name, str):
            errs.append("preset missing non-empty name")
        if rebalance_type == "periodic":
            if self.tranche_divisor is None or int(self.tranche_divisor) < 1:
                errs.append(
                    f"preset[{self.name}] periodic strategy requires tranche_divisor >= 1"
                )
        return errs


@dataclass(frozen=True)
class StrategyCard:
    strategy_id: str
    track: str
    rebalance_type: str
    execution_timing: str
    required_data_feeds: tuple[str, ...]
    max_portfolio_weight: float
    max_single_stock_weight: float = 0.06
    max_industry_weight: float = 0.20
    signal_origin: str = "factor"
    factor_deps: tuple[FactorDependency, ...] = ()
    presets: tuple[PresetSpec, ...] = ()
    family_id: str = ""
    version: str = "1.0.0"
    description: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def effective_family_id(self) -> str:
        return self.family_id or self.strategy_id

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not self.strategy_id or not isinstance(self.strategy_id, str):
            errs.append("strategy_id must be a non-empty string")
        if self.track not in ALLOWED_TRACKS:
            errs.append(f"invalid track={self.track!r}; allowed={ALLOWED_TRACKS}")
        if self.rebalance_type not in ALLOWED_REBALANCE_TYPES:
            errs.append(
                f"invalid rebalance_type={self.rebalance_type!r}; "
                f"allowed={ALLOWED_REBALANCE_TYPES}"
            )
        if self.execution_timing not in ALLOWED_EXECUTION_TIMINGS:
            errs.append(
                f"invalid execution_timing={self.execution_timing!r}; "
                f"allowed={ALLOWED_EXECUTION_TIMINGS}"
            )
        if not self.required_data_feeds:
            errs.append("required_data_feeds must declare at least one feed")
        if not (0.0 < self.max_portfolio_weight <= 1.0):
            errs.append("max_portfolio_weight must be in (0, 1]")
        if not (0.0 < self.max_single_stock_weight <= 1.0):
            errs.append("max_single_stock_weight must be in (0, 1]")
        if not (0.0 < self.max_industry_weight <= 1.0):
            errs.append("max_industry_weight must be in (0, 1]")
        if self.signal_origin not in ALLOWED_SIGNAL_ORIGINS:
            errs.append(
                f"invalid signal_origin={self.signal_origin!r}; "
                f"allowed={ALLOWED_SIGNAL_ORIGINS}"
            )
        if self.signal_origin == "factor" and not self.factor_deps:
            errs.append("signal_origin='factor' requires non-empty factor_deps")
        for dep in self.factor_deps:
            errs.extend(dep.validate())
        if len(self.presets) == 0:
            errs.append("card must define at least 1 preset")
        if len(self.presets) > MAX_PRESETS:
            errs.append(
                f"too many presets ({len(self.presets)} > {MAX_PRESETS}); "
                "hard cap prevents preset inflation overfitting"
            )
        seen_names: set[str] = set()
        for preset in self.presets:
            if preset.name in seen_names:
                errs.append(f"duplicate preset name: {preset.name}")
            seen_names.add(preset.name)
            errs.extend(preset.validate(self.rebalance_type))
        return errs

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "family_id": self.effective_family_id,
            "version": self.version,
            "track": self.track,
            "rebalance_type": self.rebalance_type,
            "execution_timing": self.execution_timing,
            "required_data_feeds": sorted(self.required_data_feeds),
            "max_portfolio_weight": round(float(self.max_portfolio_weight), 6),
            "max_single_stock_weight": round(float(self.max_single_stock_weight), 6),
            "max_industry_weight": round(float(self.max_industry_weight), 6),
            "signal_origin": self.signal_origin,
            "factor_deps": [
                {"factor_id": d.factor_id, "usage": d.usage}
                for d in sorted(self.factor_deps, key=lambda x: (x.factor_id, x.usage))
            ],
            "presets": [
                {
                    "name": p.name,
                    "tranche_divisor": p.tranche_divisor,
                    "params": p.params,
                }
                for p in self.presets
            ],
        }


def _parse_factor_deps(raw_deps: Any) -> tuple[FactorDependency, ...]:
    if not raw_deps:
        return ()
    out: list[FactorDependency] = []
    for item in raw_deps:
        if isinstance(item, str):
            out.append(FactorDependency(factor_id=item, usage="primary"))
        elif isinstance(item, dict):
            out.append(
                FactorDependency(
                    factor_id=str(item.get("factor_id", "")),
                    usage=str(item.get("usage", "primary")),
                )
            )
    return tuple(out)


def _parse_presets(data: dict[str, Any]) -> tuple[PresetSpec, ...]:
    raw_presets = data.get("presets")
    top_td = data.get("tranche_divisor")
    if raw_presets is None:
        return (
            PresetSpec(
                name="default",
                params=dict(data.get("params", {}) or {}),
                tranche_divisor=int(top_td) if top_td is not None else None,
                description="default preset",
            ),
        )
    out: list[PresetSpec] = []
    if isinstance(raw_presets, dict):
        for name, cfg in raw_presets.items():
            cfg = cfg or {}
            td = cfg.get("tranche_divisor", top_td)
            out.append(
                PresetSpec(
                    name=str(name),
                    params=dict(cfg.get("params", cfg) or {}),
                    tranche_divisor=int(td) if td is not None else None,
                    description=str(cfg.get("description", "")),
                )
            )
    elif isinstance(raw_presets, list):
        for cfg in raw_presets:
            cfg = cfg or {}
            td = cfg.get("tranche_divisor", top_td)
            out.append(
                PresetSpec(
                    name=str(cfg.get("name", "")),
                    params=dict(cfg.get("params", {}) or {}),
                    tranche_divisor=int(td) if td is not None else None,
                    description=str(cfg.get("description", "")),
                )
            )
    return tuple(out)


def load_strategy_card(card_source: str | Path | dict[str, Any]) -> StrategyCard:
    """Load and parse a StrategyCard from a YAML file path or dictionary."""
    if isinstance(card_source, (str, Path)):
        raw = yaml.safe_load(Path(card_source).read_text(encoding="utf-8")) or {}
    elif isinstance(card_source, dict):
        raw = dict(card_source)
    else:
        raise TypeError(f"Unsupported card_source type: {type(card_source)!r}")

    feeds = raw.get("required_data_feeds") or []
    return StrategyCard(
        strategy_id=str(raw.get("strategy_id", "")),
        track=str(raw.get("track", "low_freq")),
        rebalance_type=str(raw.get("rebalance_type", "periodic")),
        execution_timing=str(raw.get("execution_timing", "t_close_to_t1_vwap")),
        required_data_feeds=tuple(str(f) for f in feeds),
        max_portfolio_weight=float(raw.get("max_portfolio_weight", 0.25)),
        max_single_stock_weight=float(raw.get("max_single_stock_weight", 0.06)),
        max_industry_weight=float(raw.get("max_industry_weight", 0.20)),
        signal_origin=str(raw.get("signal_origin", "factor")),
        factor_deps=_parse_factor_deps(raw.get("factor_deps")),
        presets=_parse_presets(raw),
        family_id=str(raw.get("family_id", "")),
        version=str(raw.get("version", "1.0.0")),
        description=str(raw.get("description", "")),
        raw=raw,
    )


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove docstrings so comment/docstring edits do not invalidate logic_sha256."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return tree


def compute_logic_sha256(entrypoint_obj: Any | None, card: StrategyCard) -> str:
    """Compute AST-normalized source hash + canonical card JSON hash."""
    h = hashlib.sha256()
    card_bytes = json.dumps(card.to_canonical_dict(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    h.update(b"CARD:")
    h.update(card_bytes)
    if entrypoint_obj is not None:
        try:
            src = textwrap.dedent(inspect.getsource(entrypoint_obj))
            tree = _strip_docstrings(ast.parse(src))
            ast_dump = ast.dump(tree, include_attributes=False)
            h.update(b"|AST:")
            h.update(ast_dump.encode("utf-8"))
        except (OSError, TypeError, SyntaxError):
            h.update(b"|QUALNAME:")
            h.update(
                f"{getattr(entrypoint_obj, '__module__', '')}:{getattr(entrypoint_obj, '__qualname__', repr(entrypoint_obj))}".encode(
                    "utf-8"
                )
            )
    return h.hexdigest()
