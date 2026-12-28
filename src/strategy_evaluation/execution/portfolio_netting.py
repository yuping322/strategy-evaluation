"""Cross-strategy portfolio netting, overlap resolution, gross-exposure guard & overlay risk caps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_evaluation._normalize import is_finite_number, normalize_date_series
from strategy_evaluation.contracts.protocol import normalize_signals_frame
from strategy_evaluation.data.qdata_lake import canonicalize_a_share_symbol
from strategy_evaluation.execution.sizing import canonical_industry_bucket, has_known_industries

ALLOWED_OVERLAP_POLICIES = ("weighted_sum", "max_cap")


@dataclass(frozen=True)
class PortfolioSleeveInput:
    strategy_id: str
    preset: str
    weight: float
    weights_df: pd.DataFrame


@dataclass(frozen=True)
class PortfolioOverlay:
    max_single_stock_weight: float = 0.06
    max_industry_weight: float = 0.20
    overlap_policy: str = "weighted_sum"  # "weighted_sum" | "max_cap"
    cash_sweep_symbol: str | None = None

    def __post_init__(self) -> None:
        if self.overlap_policy not in ALLOWED_OVERLAP_POLICIES:
            raise ValueError(
                f"Invalid overlap_policy={self.overlap_policy!r}; allowed={ALLOWED_OVERLAP_POLICIES}"
            )
        if not is_finite_number(self.max_single_stock_weight) or not (
            0.0 < float(self.max_single_stock_weight) <= 1.0
        ):
            raise ValueError(
                f"Invalid overlay.max_single_stock_weight={self.max_single_stock_weight!r}; must be finite in (0, 1]"
            )
        if not is_finite_number(self.max_industry_weight) or not (
            0.0 < float(self.max_industry_weight) <= 1.0
        ):
            raise ValueError(
                f"Invalid overlay.max_industry_weight={self.max_industry_weight!r}; must be finite in (0, 1]"
            )
        if self.cash_sweep_symbol is not None:
            if not isinstance(self.cash_sweep_symbol, str) or not self.cash_sweep_symbol.strip():
                raise ValueError(
                    f"Invalid overlay.cash_sweep_symbol={self.cash_sweep_symbol!r}; must be non-empty string or None"
                )


@dataclass
class NettedPortfolioResult:
    combined_weights: pd.DataFrame
    unnetted_ann_turnover: float
    netted_ann_turnover: float
    netting_savings_ratio: float
    max_single_stock_observed: float
    max_industry_observed: float
    max_gross_exposure_observed: float


def _ann_turnover_from_wide(wide: pd.DataFrame) -> float:
    if len(wide) < 2:
        return 0.0
    delta = wide.diff().abs().sum(axis=1).iloc[1:]
    return float(0.5 * delta.mean() * 252.0)


def combine_sleeve_weights(
    sleeves: list[PortfolioSleeveInput],
    overlay: PortfolioOverlay | None = None,
    industries: dict[str, str] | None = None,
) -> NettedPortfolioResult:
    """Combine multiple approved preset weight DataFrames with cross-strategy netting & caps."""
    ov = overlay or PortfolioOverlay()
    if not sleeves:
        raise ValueError("combine_sleeve_weights requires at least one sleeve")
    if ov.overlap_policy not in ALLOWED_OVERLAP_POLICIES:
        raise ValueError(
            f"Invalid overlap_policy={ov.overlap_policy!r}; allowed={ALLOWED_OVERLAP_POLICIES}"
        )
    if not is_finite_number(ov.max_single_stock_weight) or not (0.0 < float(ov.max_single_stock_weight) <= 1.0):
        raise ValueError(
            f"Invalid overlay.max_single_stock_weight={ov.max_single_stock_weight!r}; must be finite in (0, 1]"
        )
    if not is_finite_number(ov.max_industry_weight) or not (0.0 < float(ov.max_industry_weight) <= 1.0):
        raise ValueError(
            f"Invalid overlay.max_industry_weight={ov.max_industry_weight!r}; must be finite in (0, 1]"
        )
    if ov.cash_sweep_symbol is not None:
        if not isinstance(ov.cash_sweep_symbol, str) or not ov.cash_sweep_symbol.strip():
            raise ValueError(
                f"Invalid overlay.cash_sweep_symbol={ov.cash_sweep_symbol!r}; must be non-empty string or None"
            )
    for sl in sleeves:
        if not is_finite_number(sl.weight) or float(sl.weight) <= 0.0:
            raise ValueError(
                f"Invalid sleeve weight={sl.weight!r} for strategy_id={sl.strategy_id!r}; must be finite > 0"
            )

    wide_sleeves: list[tuple[float, pd.DataFrame]] = []
    all_dates: set[pd.Timestamp] = set()
    all_syms: set[str] = set()
    for sl in sleeves:
        if not isinstance(sl.weights_df, pd.DataFrame):
            raise TypeError(
                f"Sleeve {sl.strategy_id!r} weights_df must be a DataFrame, got {type(sl.weights_df)!r}"
            )
        if sl.weights_df.columns.has_duplicates:
            dup_cols = sl.weights_df.columns[sl.weights_df.columns.duplicated()].unique().tolist()
            raise ValueError(f"Sleeve {sl.strategy_id!r} contains duplicate column names: {dup_cols}")
        df = normalize_signals_frame(sl.weights_df)
        missing_sl = [c for c in ("date", "symbol", "weight") if c not in df.columns]
        if missing_sl:
            raise ValueError(f"Sleeve {sl.strategy_id!r} missing required columns: {missing_sl}")
        df["date"] = normalize_date_series(df["date"])
        if df["date"].isna().any():
            raise ValueError(f"Sleeve {sl.strategy_id!r} contains unparseable/NaT dates")
        if not df.empty and (df["symbol"].isna().any() or (df["symbol"].astype(str).str.strip() == "").any()):
            raise ValueError(f"Sleeve {sl.strategy_id!r} contains null or blank symbol values")
        df["symbol"] = df["symbol"].astype(str)
        raw_w_col = df["weight"]
        if pd.api.types.is_bool_dtype(raw_w_col) or (
            raw_w_col.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in raw_w_col)
        ):
            raise ValueError(f"Sleeve {sl.strategy_id!r} contains boolean weights")
        df["weight"] = pd.to_numeric(raw_w_col, errors="coerce")
        if not df.empty:
            w_vals = df["weight"].to_numpy(dtype=float)
            if not np.isfinite(w_vals).all():
                raise ValueError(
                    f"Sleeve {sl.strategy_id!r} contains non-finite or non-numeric weights"
                )
            if (w_vals < -1e-12).any():
                raise ValueError(
                    f"Sleeve {sl.strategy_id!r} contains negative (short) weights"
                )
        w = df.pivot_table(index="date", columns="symbol", values="weight", aggfunc="sum").fillna(0.0)
        wide_sleeves.append((float(sl.weight), w))
        all_dates.update(w.index)
        all_syms.update(w.columns)

    idx = pd.DatetimeIndex(sorted(all_dates))
    cols = sorted(all_syms)

    aligned = [
        (alloc, w.reindex(index=idx, columns=cols).fillna(0.0) * alloc)
        for alloc, w in wide_sleeves
    ]
    unnetted_to = sum(_ann_turnover_from_wide(mat) for _, mat in aligned)

    if ov.overlap_policy == "max_cap":
        combined = aligned[0][1].copy()
        for _, mat in aligned[1:]:
            combined = combined.combine(mat, lambda a, b: a.combine(b, max))
    else:
        combined = sum((mat for _, mat in aligned), pd.DataFrame(0.0, index=idx, columns=cols))

    # Enforce portfolio-level single-stock cap
    combined = combined.clip(lower=0.0, upper=ov.max_single_stock_weight)

    # Enforce portfolio-level industry cap (including UNKNOWN bucket when real industries exist)
    ind_groups: dict[str, list[str]] = {}
    if has_known_industries(industries):
        assert industries is not None
        for s in cols:
            ind = canonical_industry_bucket(industries.get(s))
            ind_groups.setdefault(ind, []).append(s)
        if ov.max_industry_weight < 1.0:
            for syms in ind_groups.values():
                ind_sum = combined[syms].sum(axis=1)
                scale = (ov.max_industry_weight / ind_sum.replace(0.0, float("nan"))).clip(upper=1.0).fillna(1.0)
                combined[syms] = combined[syms].mul(scale, axis=0)

    # Enforce strict no-leverage gross exposure <= 1.0 (protects max_cap policy)
    row_sum = combined.sum(axis=1)
    gross_scale = (1.0 / row_sum.replace(0.0, float("nan"))).clip(upper=1.0).fillna(1.0)
    combined = combined.mul(gross_scale, axis=0)

    max_ind_obs = 0.0
    if ind_groups and not combined.empty:
        for syms in ind_groups.values():
            max_ind_obs = max(max_ind_obs, float(combined[syms].sum(axis=1).max()))

    netted_to = _ann_turnover_from_wide(combined)
    savings = (unnetted_to - netted_to) / unnetted_to if unnetted_to > 1e-12 else 0.0
    max_single_obs = float(combined.max().max()) if not combined.empty else 0.0
    max_gross_obs = float(combined.sum(axis=1).max()) if not combined.empty else 0.0

    # Optional idle cash sweep
    if ov.cash_sweep_symbol:
        sweep_sym = canonicalize_a_share_symbol(ov.cash_sweep_symbol)
        idle = (1.0 - combined.sum(axis=1)).clip(lower=0.0)
        combined[sweep_sym] = combined.get(sweep_sym, 0.0) + idle

    stacked = combined.stack().reset_index()
    stacked.columns = ["date", "symbol", "weight"]
    stacked = stacked[stacked["weight"] > 1e-10].sort_values(["date", "symbol"]).reset_index(drop=True)

    return NettedPortfolioResult(
        combined_weights=stacked,
        unnetted_ann_turnover=float(unnetted_to),
        netted_ann_turnover=float(netted_to),
        netting_savings_ratio=float(savings),
        max_single_stock_observed=max_single_obs,
        max_industry_observed=max_ind_obs,
        max_gross_exposure_observed=max_gross_obs,
    )
