"""Unified StrategyCard schema and AST-normalized logic hashing."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from strategy_evaluation._normalize import is_finite_number


def _contains_non_finite(obj: Any) -> bool:
    import numbers

    if isinstance(obj, bool):
        return False
    if isinstance(obj, numbers.Real):
        return not math.isfinite(float(obj))
    if isinstance(obj, dict):
        return any(_contains_non_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_non_finite(v) for v in obj)
    return False

ALLOWED_TRACKS = ("low_freq", "mid_freq", "event_pulse")
ALLOWED_EXECUTION_TIMINGS = (
    "t_close_to_t1_open",
    "t_close_to_t1_vwap",
    "t1_premarket_0915",
)
ALLOWED_REBALANCE_TYPES = ("periodic", "event")
ALLOWED_SIGNAL_ORIGINS = ("factor", "non_factor")
ALLOWED_FACTOR_USAGES = ("primary", "gate", "overlay")
ALLOWED_SIGNAL_SEMANTICS = ("auto", "target_portfolio", "entry_cohort")
MAX_PRESETS = 3
ALLOWED_QUALIFIED_FUNCTIONS = ("RETURN", "PROTECTION", "DIVERSIFICATION", "EXECUTION")
ALLOWED_IMPLEMENTATION_FORMS = ("STANDALONE", "OVERLAY", "TIMING")

_ENTRY_MODEL_MAP: dict[str, str] = {
    "next_open": "t_close_to_t1_open",
    "t_close_to_t1_open": "t_close_to_t1_open",
    "next_vwap": "t_close_to_t1_vwap",
    "next_close": "t_close_to_t1_vwap",
    "t_close_to_t1_vwap": "t_close_to_t1_vwap",
    "premarket_0915": "t1_premarket_0915",
    "t1_premarket_0915": "t1_premarket_0915",
}


@dataclass(frozen=True)
class FactorDependency:
    factor_id: str
    usage: str = "primary"  # "primary", "gate", or "overlay"

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not isinstance(self.factor_id, str) or not self.factor_id.strip():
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
        if not isinstance(self.name, str) or not self.name.strip():
            errs.append("preset missing non-empty name")
        elif "/" in self.name or "\\" in self.name or ".." in self.name or "\x00" in self.name:
            errs.append(f"preset[{self.name}] contains forbidden path characters")
        if self.tranche_divisor is not None:
            td_ok = (
                is_finite_number(self.tranche_divisor)
                and int(float(self.tranche_divisor)) == float(self.tranche_divisor)
                and int(float(self.tranche_divisor)) >= 1
            )
            if not td_ok:
                errs.append(
                    f"preset[{self.name}] invalid tranche_divisor={self.tranche_divisor!r} (must be integer >= 1)"
                )
        elif rebalance_type == "periodic":
            errs.append(
                f"preset[{self.name}] periodic strategy requires tranche_divisor >= 1"
            )
        if _contains_non_finite(self.params):
            errs.append(f"preset[{self.name}] params contain non-finite numeric values")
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
    hold_days: int = 1
    benchmark: str = ""
    qualified_functions: tuple[str, ...] = ("RETURN",)
    implementation_form: str = "STANDALONE"
    max_gross_capacity_cny: float | None = None
    style_groups: tuple[str, ...] = ()
    approved_horizons: tuple[str, ...] = ("5D", "20D")
    signal_semantics: str = "auto"
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def effective_family_id(self) -> str:
        return self.family_id or self.strategy_id

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not isinstance(self.strategy_id, str) or not self.strategy_id.strip():
            errs.append("strategy_id must be a non-empty string")
        elif "/" in self.strategy_id or "\\" in self.strategy_id or ".." in self.strategy_id or "\x00" in self.strategy_id:
            errs.append("strategy_id contains forbidden path characters")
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
        if self.signal_semantics not in ALLOWED_SIGNAL_SEMANTICS:
            errs.append(
                f"invalid signal_semantics={self.signal_semantics!r}; "
                f"allowed={ALLOWED_SIGNAL_SEMANTICS}"
            )
        if not self.required_data_feeds or any(not str(f).strip() for f in self.required_data_feeds):
            errs.append("required_data_feeds must declare at least one non-empty feed")
        if not is_finite_number(self.max_portfolio_weight) or not (0.0 < float(self.max_portfolio_weight) <= 1.0):
            errs.append("max_portfolio_weight must be in (0, 1]")
        if not is_finite_number(self.max_single_stock_weight) or not (0.0 < float(self.max_single_stock_weight) <= 1.0):
            errs.append("max_single_stock_weight must be in (0, 1]")
        if not is_finite_number(self.max_industry_weight) or not (0.0 < float(self.max_industry_weight) <= 1.0):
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
        bad_funcs = [f for f in self.qualified_functions if f not in ALLOWED_QUALIFIED_FUNCTIONS]
        if not self.qualified_functions or bad_funcs:
            errs.append(
                f"invalid qualified_functions={self.qualified_functions!r}; "
                f"allowed={ALLOWED_QUALIFIED_FUNCTIONS}"
            )
        if self.implementation_form not in ALLOWED_IMPLEMENTATION_FORMS:
            errs.append(
                f"invalid implementation_form={self.implementation_form!r}; "
                f"allowed={ALLOWED_IMPLEMENTATION_FORMS}"
            )
        if (
            not is_finite_number(self.hold_days)
            or int(float(self.hold_days)) != float(self.hold_days)
            or int(float(self.hold_days)) < 1
        ):
            errs.append("hold_days must be >= 1")
        if self.max_gross_capacity_cny is not None:
            if not is_finite_number(self.max_gross_capacity_cny) or float(self.max_gross_capacity_cny) <= 0.0:
                errs.append("max_gross_capacity_cny must be finite and positive when provided")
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
            "signal_semantics": self.signal_semantics,
            "hold_days": int(float(self.hold_days)) if is_finite_number(self.hold_days) else 0,
            "benchmark": self.benchmark,
            "qualified_functions": list(self.qualified_functions),
            "implementation_form": self.implementation_form,
            "max_gross_capacity_cny": (
                round(float(self.max_gross_capacity_cny), 2)
                if self.max_gross_capacity_cny is not None and is_finite_number(self.max_gross_capacity_cny)
                else None
            ),
            "style_groups": sorted(self.style_groups),
            "approved_horizons": list(self.approved_horizons),
            "required_data_feeds": sorted(self.required_data_feeds),
            "max_portfolio_weight": round(float(self.max_portfolio_weight), 6) if is_finite_number(self.max_portfolio_weight) else None,
            "max_single_stock_weight": round(float(self.max_single_stock_weight), 6) if is_finite_number(self.max_single_stock_weight) else None,
            "max_industry_weight": round(float(self.max_industry_weight), 6) if is_finite_number(self.max_industry_weight) else None,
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
    if isinstance(raw_deps, str):
        return (FactorDependency(factor_id=raw_deps, usage="primary"),)
    if not isinstance(raw_deps, (list, tuple)):
        return (FactorDependency(factor_id="", usage="invalid"),)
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
        else:
            out.append(FactorDependency(factor_id="", usage="invalid"))
    return tuple(out)


def _is_saa_nested_schema(raw: dict[str, Any]) -> bool:
    schema_ver = str(raw.get("schema_version", "")).strip().lower()
    if schema_ver.startswith("strategy_card/"):
        return True
    nested_keys = ("data", "risk_budget", "execution", "signal_definition", "evidence")
    return any(isinstance(raw.get(k), dict) for k in nested_keys)


def _extract_feeds(raw: dict[str, Any]) -> tuple[str, ...]:
    top_feeds = raw.get("required_data_feeds")
    if top_feeds:
        if isinstance(top_feeds, str):
            return (top_feeds.strip(),) if top_feeds.strip() else ()
        if isinstance(top_feeds, (list, tuple)):
            return tuple(str(f) for f in top_feeds if f)
        return ()
    data_blk = raw.get("data")
    if isinstance(data_blk, dict):
        sources = data_blk.get("sources") or []
        out: list[str] = []
        for src in sources:
            if isinstance(src, dict):
                name = src.get("logical_name") or src.get("name") or src.get("dataset_id")
                if name:
                    out.append(str(name))
            elif isinstance(src, str) and src.strip():
                out.append(src.strip())
        if out:
            return tuple(dict.fromkeys(out))
    return ()


def _infer_benchmark(raw: dict[str, Any], feeds: tuple[str, ...]) -> str:
    explicit = raw.get("benchmark")
    if explicit:
        return str(explicit).strip()
    raw_sig_def = raw.get("signal_definition")
    sig_def: dict[str, Any] = raw_sig_def if isinstance(raw_sig_def, dict) else {}
    raw_params = raw.get("parameters")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    hints = " ".join(
        str(x).lower()
        for x in (
            raw.get("strategy_id", ""),
            sig_def.get("beta", ""),
            params.get("pool", ""),
            params.get("universe", ""),
            " ".join(feeds),
        )
        if x
    )
    if "csi1800" in hints or "zz1800" in hints:
        return "CSI1800"
    if "csi800" in hints or "zz800" in hints or "000906" in hints:
        return "CSI800"
    if "csi300" in hints or "hs300" in hints or "000300" in hints:
        return "000300.SH"
    if "csi500" in hints or "zz500" in hints or "000905" in hints:
        return "000905.SH"
    if "csi1000" in hints or "zz1000" in hints or "000852" in hints:
        return "000852.SH"
    return ""


def _safe_weight(val: Any, default: float) -> float:
    """Return default when val is None/non-finite; preserve out-of-range finite numbers for card.validate() to reject."""
    if val is None or not is_finite_number(val):
        return default
    return float(val)


def _safe_int_opt(val: Any) -> int | None:
    if val is None:
        return None
    if not is_finite_number(val):
        return 0
    fval = float(val)
    if int(fval) != fval:
        return 0
    return int(fval)


def _parse_presets(data: dict[str, Any], *, is_saa_nested: bool = False) -> tuple[PresetSpec, ...]:
    raw_presets = data.get("presets")
    top_td = data.get("tranche_divisor")
    if top_td is None and is_saa_nested:
        raw_params_blk = data.get("parameters")
        params_blk: dict[str, Any] = raw_params_blk if isinstance(raw_params_blk, dict) else {}
        td_hint = params_blk.get("tranche_divisor", params_blk.get("n_tranches"))
        if td_hint is not None:
            try:
                top_td = max(1, int(td_hint))
            except (TypeError, ValueError):
                top_td = 1
        else:
            top_td = 1
    if raw_presets is None:
        params_dict = data.get("params")
        if params_dict is None and is_saa_nested and isinstance(data.get("parameters"), dict):
            params_dict = data.get("parameters")
        return (
            PresetSpec(
                name="default",
                params=dict(params_dict or {}) if isinstance(params_dict, dict) else {},
                tranche_divisor=_safe_int_opt(top_td),
                description="default preset",
            ),
        )
    out: list[PresetSpec] = []
    if isinstance(raw_presets, dict):
        for name, cfg in raw_presets.items():
            if not isinstance(cfg, dict):
                cfg = {}
            td = cfg.get("tranche_divisor", top_td)
            p_raw = cfg.get("params", cfg)
            out.append(
                PresetSpec(
                    name=str(name),
                    params=dict(p_raw) if isinstance(p_raw, dict) else {},
                    tranche_divisor=_safe_int_opt(td),
                    description=str(cfg.get("description", "")),
                )
            )
    elif isinstance(raw_presets, list):
        for cfg in raw_presets:
            if not isinstance(cfg, dict):
                cfg = {}
            td = cfg.get("tranche_divisor", top_td)
            p_raw = cfg.get("params", {})
            out.append(
                PresetSpec(
                    name=str(cfg.get("name", "")),
                    params=dict(p_raw) if isinstance(p_raw, dict) else {},
                    tranche_divisor=_safe_int_opt(td),
                    description=str(cfg.get("description", "")),
                )
            )
    return tuple(out)


def load_strategy_card(card_source: str | Path | dict[str, Any]) -> StrategyCard:
    """Load and parse a StrategyCard from a YAML file path or dictionary.

    Supports both native flat strategy-evaluation cards and SAA nested
    `strategy_card/1.1` YAML cards (data.sources, risk_budget, execution,
    signal_definition, evidence, parameters).
    """
    if isinstance(card_source, (str, Path)):
        loaded = yaml.safe_load(Path(card_source).read_text(encoding="utf-8"))
        if loaded is None:
            raw = {}
        elif isinstance(loaded, dict):
            raw = loaded
        else:
            raise ValueError(f"StrategyCard YAML root must be a mapping, got {type(loaded).__name__}")
    elif isinstance(card_source, dict):
        raw = dict(card_source)
    else:
        raise TypeError(f"Unsupported card_source type: {type(card_source)!r}")

    is_saa = _is_saa_nested_schema(raw)
    feeds = _extract_feeds(raw)

    raw_rb = raw.get("risk_budget")
    rb: dict[str, Any] = raw_rb if isinstance(raw_rb, dict) else {}
    raw_exec_blk = raw.get("execution")
    exec_blk: dict[str, Any] = raw_exec_blk if isinstance(raw_exec_blk, dict) else {}
    raw_sig_def = raw.get("signal_definition")
    sig_def: dict[str, Any] = raw_sig_def if isinstance(raw_sig_def, dict) else {}
    raw_params_blk = raw.get("parameters")
    params_blk: dict[str, Any] = raw_params_blk if isinstance(raw_params_blk, dict) else {}
    raw_ev_blk = raw.get("evidence")
    ev_blk: dict[str, Any] = raw_ev_blk if isinstance(raw_ev_blk, dict) else {}

    # Hold days
    raw_hd = raw.get("hold_days")
    if raw_hd is None:
        raw_hd = sig_def.get("hold_days", params_blk.get("hold_days", 1))
    if raw_hd is None:
        hold_days = 1
    elif not is_finite_number(raw_hd):
        hold_days = 0
    else:
        f_hd = float(raw_hd)
        hold_days = int(f_hd) if int(f_hd) == f_hd else 0

    # Rebalance type
    rebalance_type = raw.get("rebalance_type")
    if not rebalance_type:
        reb_hint = str(sig_def.get("rebalance", "")).lower()
        rebalance_type = "event" if ("event" in reb_hint or "trigger" in reb_hint) else "periodic"

    # Track
    track = raw.get("track")
    if not track:
        if is_saa:
            if rebalance_type == "event" or hold_days <= 3:
                track = "event_pulse"
            elif hold_days <= 10:
                track = "mid_freq"
            else:
                track = "low_freq"
        else:
            track = "low_freq"

    # Execution timing
    exec_timing = raw.get("execution_timing")
    if not exec_timing:
        entry_model = str(exec_blk.get("entry_model", "")).strip().lower()
        if not entry_model:
            exec_timing = "t_close_to_t1_vwap"
        else:
            exec_timing = _ENTRY_MODEL_MAP.get(entry_model, entry_model)

    # Signal semantics (auto / target_portfolio / entry_cohort)
    signal_semantics = str(
        raw.get("signal_semantics") or sig_def.get("signal_semantics") or "auto"
    ).strip().lower()

    # Risk budget caps
    max_port = _safe_weight(
        raw.get("max_portfolio_weight", rb.get("max_portfolio_weight")),
        0.25,
    )
    max_single = _safe_weight(
        raw.get(
            "max_single_stock_weight",
            rb.get("max_single_name_weight", rb.get("max_single_stock_weight", params_blk.get("max_single_weight"))),
        ),
        0.06,
    )
    max_ind = _safe_weight(
        raw.get(
            "max_industry_weight",
            rb.get("max_industry_weight", params_blk.get("max_industry_weight")),
        ),
        0.20,
    )

    # Factor deps & signal_origin
    factor_deps = _parse_factor_deps(raw.get("factor_deps"))
    signal_origin = raw.get("signal_origin")
    if not signal_origin:
        if is_saa and not factor_deps:
            signal_origin = "non_factor"
        else:
            signal_origin = "factor"

    family_id = str(raw.get("family_id") or ev_blk.get("experiment_family") or "")
    description = str(raw.get("description") or raw.get("display_name") or "")
    benchmark = _infer_benchmark(raw, feeds)

    return StrategyCard(
        strategy_id=str(raw.get("strategy_id", "")),
        track=str(track),
        rebalance_type=str(rebalance_type),
        execution_timing=str(exec_timing),
        required_data_feeds=feeds,
        max_portfolio_weight=max_port,
        max_single_stock_weight=max_single,
        max_industry_weight=max_ind,
        signal_origin=str(signal_origin),
        factor_deps=factor_deps,
        presets=_parse_presets(raw, is_saa_nested=is_saa),
        family_id=family_id,
        version=str(raw.get("version", "1.0.0")),
        description=description,
        hold_days=hold_days,
        benchmark=benchmark,
        qualified_functions=(
            (raw["qualified_functions"],)
            if isinstance(raw.get("qualified_functions"), str)
            else tuple(str(x) for x in (raw.get("qualified_functions") or ["RETURN"]))
        ),
        implementation_form=str(raw.get("implementation_form", "STANDALONE")),
        max_gross_capacity_cny=(
            float(raw["max_gross_capacity_cny"])
            if is_finite_number(raw.get("max_gross_capacity_cny"))
            else (float("nan") if raw.get("max_gross_capacity_cny") is not None else None)
        ),
        style_groups=(
            (raw["style_groups"],)
            if isinstance(raw.get("style_groups"), str)
            else tuple(str(x) for x in (raw.get("style_groups") or []))
        ),
        approved_horizons=(
            (raw["approved_horizons"],)
            if isinstance(raw.get("approved_horizons"), str)
            else tuple(str(x) for x in (raw.get("approved_horizons") or ["5D", "20D"]))
        ),
        signal_semantics=signal_semantics,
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
    card_bytes = json.dumps(card.to_canonical_dict(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False).encode(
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
