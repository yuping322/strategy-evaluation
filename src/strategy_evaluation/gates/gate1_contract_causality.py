"""Gate 1: Contract, factor whitelist, production feeds, multi-vector causality, statelessness & 0-seed determinism."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import is_finite_number, normalize_date_series
from strategy_evaluation.bundle.reference import ReferenceBundle
from strategy_evaluation.contracts.card import PresetSpec, StrategyCard
from strategy_evaluation.contracts.factor_manifest import (
    FactorManifest,
    validate_card_against_manifest,
)
from strategy_evaluation.contracts.protocol import (
    StrategyBuilder,
    StrategyContext,
    compute_weights_sha256,
    validate_target_weights_frame,
)
from strategy_evaluation.data.qdata_lake import canonicalize_a_share_symbol

_FORBIDDEN_FUTURE_PREFIXES = (
    "future_",
    "fwd_",
    "next_",
    "target_",
    "label_",
    "lead_",
    "oracle_",
    "shift_neg",
)
_FORBIDDEN_FUTURE_SUFFIXES = (
    "_future",
    "_fwd",
    "_next",
    "_target",
    "_label",
    "_lead",
    "_oracle",
)
_FORBIDDEN_FUTURE_EXACT = frozenset(
    {"label", "target", "y", "y_ret", "fwd_ret", "next_ret", "future_ret", "lead_ret"}
)
_FORBIDDEN_FUTURE_REGEX = re.compile(r"(?:^|_)(?:t\+?[1-9]\d*|lead\d+|fwd\d+)(?:$|_)")


@dataclass(frozen=True)
class Gate1Result:
    passed: bool
    reasons: tuple[str, ...]
    soft_warnings: tuple[str, ...]
    causality_5cutoff_pass: bool | None
    determinism_0seed_pass: bool | None
    manifest_commit: str | None


def _detect_forbidden_future_columns(columns: pd.Index) -> list[str]:
    out: list[str] = []
    for col in columns:
        low = str(col).strip().lower()
        if (
            low in _FORBIDDEN_FUTURE_EXACT
            or low.startswith(_FORBIDDEN_FUTURE_PREFIXES)
            or low.endswith(_FORBIDDEN_FUTURE_SUFFIXES)
            or bool(_FORBIDDEN_FUTURE_REGEX.search(low))
        ):
            out.append(str(col))
    return out


_STANDARD_MARKET_COLS = frozenset(
    {
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "vwap",
        "raw_close",
        "pre_close",
        "volume",
        "vol",
        "amount",
        "amount_cny",
        "adv20",
        "adj_factor",
        "turnover",
        "pct_chg",
        "change",
        "industry",
        "is_suspended",
        "is_limit_up",
        "is_limit_down",
        "is_st",
        "market_cap",
        "circulating_market_cap",
        "circ_mv",
        "total_mv",
    }
)


def _detect_empirical_future_columns(market_data: pd.DataFrame) -> list[str]:
    """Detect arbitrarily named numeric columns that empirically leak forward returns.

    Even if a pipeline renames a leaked label column to 'feat_99' (evading name patterns),
    an empirical |corr| > 0.35 with 1d forward return or > 0.45 with 5d forward return
    across >= 200 rows is statistically impossible for any real causal A-share factor.
    """
    if market_data.empty or not {"date", "symbol", "close"}.issubset(market_data.columns):
        return []
    extra_cols = [
        str(c)
        for c in market_data.columns
        if str(c).strip().lower() not in _STANDARD_MARKET_COLS
    ]
    if not extra_cols:
        return []

    if market_data.columns.has_duplicates:
        return []
    df = market_data[["date", "symbol", "close"] + extra_cols].copy()
    df["date"] = normalize_date_series(df["date"], coerce=True)
    df = df.dropna(subset=["date", "symbol"])
    df = df.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")
    c_num = pd.to_numeric(df["close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    c_pos = c_num.where(c_num > 0.0)
    df["_c_pos"] = c_pos
    fwd1 = df.groupby("symbol", sort=False)["_c_pos"].shift(-1) / c_pos - 1.0
    fwd5 = df.groupby("symbol", sort=False)["_c_pos"].shift(-5) / c_pos - 1.0
    fwd20 = df.groupby("symbol", sort=False)["_c_pos"].shift(-20) / c_pos - 1.0

    def _max_abs_corr(a: pd.Series, b: pd.Series) -> float:
        pair = pd.concat([a, b], axis=1).dropna()
        if len(pair) < 200:
            return 0.0
        s0, s1 = pair.iloc[:, 0], pair.iloc[:, 1]
        if float(s0.std(ddof=1)) <= 1e-12 or float(s1.std(ddof=1)) <= 1e-12:
            return 0.0
        cp = abs(float(s0.corr(s1)))
        cs = abs(float(s0.corr(s1, method="spearman")))
        vals = [v for v in (cp, cs) if np.isfinite(v)]
        return max(vals) if vals else 0.0

    def _categorical_eta(cat_ser: pd.Series, target: pd.Series) -> float:
        """Permutation-invariant 1-way ANOVA correlation ratio eta = sqrt(SS_between / SS_total)."""
        pair = pd.concat([cat_ser.rename("__cat__"), target.rename("__y__")], axis=1).dropna()
        if len(pair) < 200:
            return 0.0
        n_cats = int(pair["__cat__"].nunique())
        if n_cats < 2 or n_cats > 50:
            return 0.0
        y = pair["__y__"].to_numpy(dtype=float)
        y_mean = float(y.mean())
        sst = float(np.dot(y - y_mean, y - y_mean))
        if sst <= 1e-18:
            return 0.0
        grp = pair.groupby("__cat__", sort=False, observed=True)["__y__"]
        counts = grp.count().to_numpy(dtype=float)
        means = grp.mean().to_numpy(dtype=float)
        ssb = float(np.sum(counts * ((means - y_mean) ** 2)))
        return float(np.sqrt(max(0.0, min(1.0, ssb / sst))))

    flagged: list[str] = []
    for col in extra_cols:
        ser = df[col]
        # Catch missingness-encoded future masks (e.g., 1.0 for future winners, NaN for losers)
        na_rate = float(ser.isna().mean())
        if 0.01 < na_rate < 0.99:
            pres = ser.notna().astype(float)
            if _max_abs_corr(pres, fwd1) > 0.35 or _max_abs_corr(pres, fwd5) > 0.45 or _max_abs_corr(pres, fwd20) > 0.55:
                flagged.append(col)
                continue
        if pd.api.types.is_bool_dtype(ser) or pd.api.types.is_numeric_dtype(ser):
            s_raw = ser.astype(float) if pd.api.types.is_bool_dtype(ser) else pd.to_numeric(ser, errors="coerce")
            s = s_raw.replace([np.inf, -np.inf], np.nan)
            if _max_abs_corr(s, fwd1) > 0.35 or _max_abs_corr(s, fwd5) > 0.45 or _max_abs_corr(s, fwd20) > 0.55:
                flagged.append(col)
        else:
            # First check stringified numbers (e.g. "0.032"); else check categorical ANOVA correlation ratio
            s_num = pd.to_numeric(ser, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if int(s_num.notna().sum()) >= 200:
                if _max_abs_corr(s_num, fwd1) > 0.35 or _max_abs_corr(s_num, fwd5) > 0.45 or _max_abs_corr(s_num, fwd20) > 0.55:
                    flagged.append(col)
            else:
                if _categorical_eta(ser, fwd1) > 0.35 or _categorical_eta(ser, fwd5) > 0.45 or _categorical_eta(ser, fwd20) > 0.55:
                    flagged.append(col)
    return flagged


def _check_future_column_taint(
    builder: StrategyBuilder,
    market_data: pd.DataFrame,
    card: StrategyCard,
    preset: PresetSpec,
    full_weights: pd.DataFrame,
) -> tuple[bool, list[str]]:
    """Perturb any pre-attached forward/label columns; if weights change, builder read future labels."""
    suspicious_cols = list(dict.fromkeys(_detect_forbidden_future_columns(market_data.columns) + _detect_empirical_future_columns(market_data)))
    if not suspicious_cols or full_weights.empty:
        return True, []

    tainted_md = market_data.copy()
    rng_taint = np.random.default_rng(202613)
    for col in suspicious_cols:
        ser = tainted_md[col]
        if pd.api.types.is_bool_dtype(ser):
            tainted_md[col] = rng_taint.integers(0, 2, size=len(ser)).astype(bool)
        elif pd.api.types.is_numeric_dtype(ser):
            vals = pd.to_numeric(ser, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            signs = rng_taint.choice([-1.0, 1.0], size=len(vals))
            jitter = rng_taint.normal(0.0, 1.0, size=len(vals))
            tainted_md[col] = vals * signs + jitter
        else:
            tainted_md[col] = rng_taint.choice(["__TAINT_A__", "__TAINT_B__"], size=len(ser))

    ctx = StrategyContext(
        market_data=tainted_md,
        as_of=None,
        preset_params=dict(preset.params),
        card=card,
        seed=0,
    )
    tainted_raw = builder(ctx)
    tainted_w, errs = validate_target_weights_frame(tainted_raw)
    if errs or compute_weights_sha256(tainted_w) != compute_weights_sha256(full_weights):
        return False, [
            f"LOOKAHEAD_FUTURE_COLUMN_USED: builder output depends on forbidden forward/label columns {suspicious_cols}"
        ]
    return True, []


def _check_future_suffix_perturbation(
    builder: StrategyBuilder,
    md: pd.DataFrame,
    card: StrategyCard,
    preset: PresetSpec,
    full_weights: pd.DataFrame,
    active_dates: list[pd.Timestamp],
) -> tuple[bool, list[str]]:
    """Perturb numeric market columns strictly AFTER cutoff while keeping as_of=None and full frame length.

    Defeats as_of sniffers, length-branching cheats, and hidden future-dependent calculations.
    """
    if not active_dates:
        return True, []

    if len(active_dates) < 4:
        probe_cutoffs = sorted({pd.Timestamp(d) for d in active_dates})
    else:
        probe_cutoffs = sorted(
            {
                pd.Timestamp(active_dates[max(0, int(len(active_dates) * 0.05))]),
                pd.Timestamp(active_dates[max(1, int(len(active_dates) * 0.20))]),
                pd.Timestamp(active_dates[len(active_dates) // 2]),
                pd.Timestamp(active_dates[int(len(active_dates) * 0.85)]),
                pd.Timestamp(active_dates[-2]),
            }
        )
    num_cols = [
        c
        for c in md.columns
        if c not in ("date", "symbol") and pd.api.types.is_numeric_dtype(md[c]) and not pd.api.types.is_bool_dtype(md[c])
    ]
    bool_cols = [
        c for c in md.columns if c not in ("date", "symbol") and pd.api.types.is_bool_dtype(md[c])
    ]
    str_cols = [
        c
        for c in md.columns
        if c not in ("date", "symbol", "industry")
        and c not in num_cols
        and c not in bool_cols
    ]
    if not num_cols and not bool_cols and not str_cols:
        return True, []

    rng = np.random.default_rng(202612)
    for cutoff in probe_cutoffs:
        future_mask = md["date"] > cutoff
        if not bool(future_mask.any()):
            continue
        pert_md = md.copy()
        n_fut = int(future_mask.sum())
        _POSITIVE_ONLY_COLS = frozenset(
            {
                "open",
                "high",
                "low",
                "close",
                "vwap",
                "raw_close",
                "pre_close",
                "volume",
                "vol",
                "amount",
                "amount_cny",
                "adv20",
                "adj_factor",
                "turnover",
                "market_cap",
                "circulating_market_cap",
                "circ_mv",
                "total_mv",
            }
        )
        # Use independent per-column multipliers for positive price/volume columns and sign-flip + jitter
        # for signed/return/extra numeric columns so sign-sniffers (e.g. pct_chg.shift(-1) > 0) cannot survive.
        for col in num_cols:
            vals = pd.to_numeric(pert_md.loc[future_mask, col], errors="coerce").to_numpy(dtype=float)
            mult_col = rng.uniform(0.55, 1.85, size=n_fut)
            if str(col).strip().lower() in _POSITIVE_ONLY_COLS:
                pert_md.loc[future_mask, col] = vals * mult_col
            else:
                signs = rng.choice([-1.0, 1.0], size=n_fut)
                jitter = rng.normal(0.0, 0.10, size=n_fut)
                pert_md.loc[future_mask, col] = vals * mult_col * signs + jitter
        if {"open", "high", "low", "close"}.issubset(pert_md.columns):
            o_v = pd.to_numeric(pert_md.loc[future_mask, "open"], errors="coerce").to_numpy(dtype=float)
            c_v = pd.to_numeric(pert_md.loc[future_mask, "close"], errors="coerce").to_numpy(dtype=float)
            hi_base = np.fmax(o_v, c_v)
            lo_base = np.fmin(o_v, c_v)
            pert_md.loc[future_mask, "high"] = hi_base * rng.uniform(1.005, 1.12, size=n_fut)
            pert_md.loc[future_mask, "low"] = lo_base * rng.uniform(0.88, 0.995, size=n_fut)
        for bcol in bool_cols:
            pert_md.loc[future_mask, bcol] = rng.integers(0, 2, size=n_fut).astype(bool)
        for scol in str_cols:
            s_vals = pert_md.loc[future_mask, scol].to_numpy()
            if len(s_vals) > 1:
                pert_md.loc[future_mask, scol] = s_vals[rng.permutation(len(s_vals))]

        ctx = StrategyContext(
            market_data=pert_md,
            as_of=None,
            preset_params=dict(preset.params),
            card=card,
            seed=0,
        )
        pert_raw = builder(ctx)
        pert_w, errs = validate_target_weights_frame(pert_raw)
        if errs:
            return False, [
                f"LOOKAHEAD_FUTURE_PERTURBATION: builder failed when data after {cutoff.date()} was perturbed ({errs[0]})"
            ]
        lhs = full_weights[full_weights["date"] <= cutoff].reset_index(drop=True)
        rhs = pert_w[pert_w["date"] <= cutoff].reset_index(drop=True)
        if compute_weights_sha256(lhs) != compute_weights_sha256(rhs):
            return False, [
                f"LOOKAHEAD_FUTURE_PERTURBATION: weights on/before {cutoff.date()} changed when future data was perturbed (as_of=None)"
            ]
    return True, []


def _check_stateless_date_shift(
    builder: StrategyBuilder,
    md: pd.DataFrame,
    card: StrategyCard,
    preset: PresetSpec,
) -> tuple[bool, list[str]]:
    """Verify builder does not replay a cached full-run DataFrame across calls.

    Shifts ctx.market_data dates by +3650 days (keeping all symbols and prices identical,
    as_of=None). Any stateless builder (including static-basket strategies) emits dates
    within the shifted window, whereas a stateful cache either leaks unshifted dates
    or collapses to empty.
    """
    if md.empty or "date" not in md.columns:
        return True, []
    shifted_md = md.copy()
    shift_delta = pd.Timedelta(days=3650)
    shifted_md["date"] = shifted_md["date"] + shift_delta
    for dt_col in shifted_md.columns:
        if dt_col != "date" and pd.api.types.is_datetime64_any_dtype(shifted_md[dt_col]):
            shifted_md[dt_col] = shifted_md[dt_col] + shift_delta
    min_sh = shifted_md["date"].min()
    max_sh = shifted_md["date"].max()

    ctx = StrategyContext(
        market_data=shifted_md,
        as_of=None,
        preset_params=dict(preset.params),
        card=card,
        seed=0,
    )
    sh_raw = builder(ctx)
    sh_w, errs = validate_target_weights_frame(sh_raw)
    if errs:
        return False, [f"STATEFUL_CACHE_LEAKAGE: builder failed on date-shifted panel ({errs[0]})"]
    if sh_w.empty:
        return False, [
            "STATEFUL_CACHE_LEAKAGE: builder returned empty weights on date-shifted panel (likely caching historical dates)"
        ]
    sh_dates = normalize_date_series(sh_w["date"])
    if bool(((sh_dates < min_sh) | (sh_dates > max_sh)).any()):
        return False, [
            "STATEFUL_CACHE_LEAKAGE: builder emitted dates outside ctx.market_data range (likely replaying cached full-run output)"
        ]
    return True, []


def _check_row_order_invariance(
    builder: StrategyBuilder,
    md: pd.DataFrame,
    card: StrategyCard,
    preset: PresetSpec,
    full_weights: pd.DataFrame,
) -> tuple[bool, list[str]]:
    """Verify builder output is invariant to input market_data row permutation.

    Catches silent bugs where builders call .shift()/.rolling() without sorting by (symbol, date).
    """
    if len(md) < 4 or full_weights.empty:
        return True, []
    shuf_md = md.sample(frac=1.0, random_state=202612).reset_index(drop=True)
    ctx = StrategyContext(
        market_data=shuf_md,
        as_of=None,
        preset_params=dict(preset.params),
        card=card,
        seed=0,
    )
    shuf_raw = builder(ctx)
    shuf_w, errs = validate_target_weights_frame(shuf_raw)
    if errs or compute_weights_sha256(shuf_w) != compute_weights_sha256(full_weights):
        return False, [
            "ROW_ORDER_DEPENDENT: builder output changed when market_data rows were shuffled (missing sort_values)"
        ]
    return True, []


def _run_5cutoff_causality(
    builder: StrategyBuilder,
    market_data: pd.DataFrame,
    card: StrategyCard,
    preset: PresetSpec,
    full_weights: pd.DataFrame,
) -> tuple[bool, list[str]]:
    if full_weights.empty:
        return False, ["causality check received empty full_weights"]

    md = market_data.copy()
    md["date"] = normalize_date_series(md["date"])
    md_max_date = md["date"].max() if not md.empty else None

    # Place cutoffs across active signal dates AND extending into the tail (95% + penultimate date)
    # so single-date or tail-lookahead cheaters cannot hide past an 85% ceiling.
    active_dates = sorted(normalize_date_series(full_weights["date"]).unique())
    if len(active_dates) < 2:
        if (
            len(active_dates) == 1
            and md_max_date is not None
            and pd.Timestamp(active_dates[0]) < md_max_date
        ):
            cutoffs = [pd.Timestamp(active_dates[0])]
        else:
            cutoffs = []
    elif len(active_dates) < 10:
        n_cut = min(5, len(active_dates) - 1)
        cutoff_indices = list(np.linspace(0, len(active_dates) - 2, n_cut, dtype=int))
        cutoffs = sorted({pd.Timestamp(active_dates[i]) for i in cutoff_indices})
    else:
        early_idx = [max(0, int(len(active_dates) * 0.05)), max(1, int(len(active_dates) * 0.12))]
        base_idx = list(
            np.linspace(
                max(1, int(len(active_dates) * 0.20)),
                int(len(active_dates) * 0.85),
                5,
                dtype=int,
            )
        )
        tail_idx = [int(len(active_dates) * 0.95), len(active_dates) - 2]
        cutoff_indices = early_idx + base_idx + tail_idx
        cutoffs = sorted({pd.Timestamp(active_dates[i]) for i in cutoff_indices})

    # 1) 7-cutoff prefix truncation probe (primary causality redline)
    for cutoff in cutoffs:
        sliced_md = md[md["date"] <= cutoff].copy()
        ctx = StrategyContext(
            market_data=sliced_md,
            as_of=cutoff,
            preset_params=dict(preset.params),
            card=card,
            seed=0,
        )
        trunc_raw = builder(ctx)
        trunc_w, errs = validate_target_weights_frame(trunc_raw)
        if errs:
            return False, [f"causality cutoff {cutoff.date()} invalid weights: {errs[0]}"]
        if (trunc_w["date"] > cutoff).any():
            return False, [
                f"LOOKAHEAD_FUTURE_DATES: builder emitted dates > cutoff {cutoff.date()}"
            ]

        lhs = full_weights[full_weights["date"] <= cutoff].reset_index(drop=True)
        rhs = trunc_w[trunc_w["date"] <= cutoff].reset_index(drop=True)
        if compute_weights_sha256(lhs) != compute_weights_sha256(rhs):
            return False, [
                f"LOOKAHEAD_LEAKAGE: weights on/before {cutoff.date()} changed when future data was truncated"
            ]

    # 2) Future-suffix perturbation probe with as_of=None & identical frame length
    pert_ok, pert_errs = _check_future_suffix_perturbation(
        builder, md, card, preset, full_weights, [pd.Timestamp(d) for d in active_dates]
    )
    if not pert_ok:
        return False, pert_errs

    # 3) Statelessness probe (catches stateful full-run cache cheats)
    stateless_ok, stateless_errs = _check_stateless_date_shift(builder, md, card, preset)
    if not stateless_ok:
        return False, stateless_errs

    # 4) Pre-attached forward/label column taint probe
    taint_ok, taint_errs = _check_future_column_taint(builder, market_data, card, preset, full_weights)
    if not taint_ok:
        return False, taint_errs

    # 5) Row-order invariance probe (catches unsorted shift/rolling bugs)
    order_ok, order_errs = _check_row_order_invariance(builder, md, card, preset, full_weights)
    if not order_ok:
        return False, order_errs
    return True, []


def run_gate1(
    *,
    card: StrategyCard,
    preset: PresetSpec,
    weights_df: pd.DataFrame,
    market_data: pd.DataFrame,
    mode: str,
    builder: StrategyBuilder | None = None,
    factor_manifest: FactorManifest | None = None,
    reference_bundle: ReferenceBundle | None = None,
    max_unknown_symbol_weight_share: float = 0.01,
    valid_symbols: frozenset[str] | None = None,
) -> Gate1Result:
    """Execute Gate 1 checks; any failure is fail-all across the strategy."""
    if mode not in ("entrypoint", "signals"):
        raise ValueError(f"Gate 1 mode must be 'entrypoint' or 'signals', got {mode!r}")
    if not is_finite_number(max_unknown_symbol_weight_share) or not (
        0.0 <= float(max_unknown_symbol_weight_share) <= 1.0
    ):
        raise ValueError(
            f"max_unknown_symbol_weight_share must be finite in [0, 1], got {max_unknown_symbol_weight_share!r}"
        )
    reasons: list[str] = []
    warnings: list[str] = []

    reasons.extend(card.validate())

    norm_w, w_errs = validate_target_weights_frame(weights_df)
    reasons.extend(w_errs)

    if not w_errs and not norm_w.empty and (norm_w["weight"] > card.max_single_stock_weight + 1e-6).any():
        warnings.append("raw weights exceed card.max_single_stock_weight (clipped in sizing)")

    # Block ghost/non-existent symbols that would silently turn into cash during replay
    if not w_errs and not norm_w.empty:
        if valid_symbols is not None:
            valid_syms = {canonicalize_a_share_symbol(s) for s in valid_symbols}
        elif not market_data.empty and "symbol" in market_data.columns:
            valid_syms = set(market_data["symbol"].dropna().map(canonicalize_a_share_symbol).unique())
        else:
            valid_syms = set()
        tot_w = float(norm_w["weight"].sum())
        if valid_syms and tot_w > 0.0:
            unk_mask = ~norm_w["symbol"].isin(valid_syms)
            unk_share = float(norm_w.loc[unk_mask, "weight"].sum() / tot_w)
            if unk_share > max_unknown_symbol_weight_share:
                reasons.append(
                    f"UNKNOWN_SYMBOLS_IN_WEIGHTS: {unk_share:.1%} of target weight references symbols absent from market_data"
                )

    mf_res = validate_card_against_manifest(card, factor_manifest)
    if not mf_res.passed:
        reasons.extend(mf_res.reasons)

    if reference_bundle is not None and reference_bundle.production_feeds_catalog:
        missing_feeds = [
            f for f in card.required_data_feeds if f not in reference_bundle.production_feeds_catalog
        ]
        if missing_feeds:
            reasons.append(
                f"MISSING_PRODUCTION_FEEDS: {missing_feeds} not in production_feeds_catalog.json"
            )

    causality_ok: bool | None = None
    determinism_ok: bool | None = None

    if mode == "entrypoint":
        if builder is None:
            reasons.append("entrypoint mode requires callable builder")
        else:
            ctx_a = StrategyContext(
                market_data=market_data.copy(),
                as_of=None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            ctx_b = StrategyContext(
                market_data=market_data.copy(),
                as_of=None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            w_a, err_a = validate_target_weights_frame(builder(ctx_a))
            w_b, err_b = validate_target_weights_frame(builder(ctx_b))
            if err_a or err_b:
                determinism_ok = False
                reasons.extend(err_a + err_b)
            elif compute_weights_sha256(w_a) != compute_weights_sha256(w_b) or (
                not w_errs and compute_weights_sha256(w_a) != compute_weights_sha256(norm_w)
            ):
                determinism_ok = False
                reasons.append("NON_DETERMINISTIC: repeated seed=0 runs produced different weights")
            else:
                determinism_ok = True

            if w_errs:
                causality_ok = False
            else:
                causality_ok, c_errs = _run_5cutoff_causality(builder, market_data, card, preset, norm_w)
                reasons.extend(c_errs)
                if causality_ok and determinism_ok:
                    # Verify cross-call state isolation: full run after truncated/perturbed/shifted probes
                    # must still match the original weights identically.
                    ctx_post = StrategyContext(
                        market_data=market_data.copy(),
                        as_of=None,
                        preset_params=dict(preset.params),
                        card=card,
                        seed=0,
                    )
                    w_post, err_post = validate_target_weights_frame(builder(ctx_post))
                    if err_post or compute_weights_sha256(w_post) != compute_weights_sha256(norm_w):
                        determinism_ok = False
                        reasons.append(
                            "STATEFUL_CROSS_CALL_POLLUTION: builder output changed after running causality probes"
                        )

    return Gate1Result(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        soft_warnings=tuple(warnings),
        causality_5cutoff_pass=causality_ok,
        determinism_0seed_pass=determinism_ok,
        manifest_commit=mf_res.manifest_commit,
    )
