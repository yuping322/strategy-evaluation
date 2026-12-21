"""Cross-strategy portfolio netting, overlap resolution, gross-exposure guard & overlay risk caps."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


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

    wide_sleeves: list[tuple[float, pd.DataFrame]] = []
    all_dates: set[pd.Timestamp] = set()
    all_syms: set[str] = set()
    for sl in sleeves:
        df = sl.weights_df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["symbol"] = df["symbol"].astype(str)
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

    # Enforce portfolio-level industry cap
    max_ind_obs = 0.0
    if industries and ov.max_industry_weight < 1.0:
        sym_to_ind = {s: industries.get(s, "UNKNOWN") for s in cols}
        ind_groups: dict[str, list[str]] = {}
        for s, ind in sym_to_ind.items():
            ind_groups.setdefault(ind, []).append(s)
        for ind, syms in ind_groups.items():
            ind_sum = combined[syms].sum(axis=1)
            scale = (ov.max_industry_weight / ind_sum.replace(0.0, float("nan"))).clip(upper=1.0).fillna(1.0)
            combined[syms] = combined[syms].mul(scale, axis=0)
            max_ind_obs = max(max_ind_obs, float(combined[syms].sum(axis=1).max()))

    # Enforce strict no-leverage gross exposure <= 1.0 (protects max_cap policy)
    row_sum = combined.sum(axis=1)
    gross_scale = (1.0 / row_sum.replace(0.0, float("nan"))).clip(upper=1.0).fillna(1.0)
    combined = combined.mul(gross_scale, axis=0)

    netted_to = _ann_turnover_from_wide(combined)
    savings = (unnetted_to - netted_to) / unnetted_to if unnetted_to > 1e-12 else 0.0
    max_single_obs = float(combined.max().max()) if not combined.empty else 0.0
    max_gross_obs = float(combined.sum(axis=1).max()) if not combined.empty else 0.0

    # Optional idle cash sweep
    if ov.cash_sweep_symbol:
        idle = (1.0 - combined.sum(axis=1)).clip(lower=0.0)
        combined[ov.cash_sweep_symbol] = combined.get(ov.cash_sweep_symbol, 0.0) + idle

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
