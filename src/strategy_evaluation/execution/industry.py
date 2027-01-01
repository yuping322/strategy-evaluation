"""Signal-date industry buckets shared by strategy and portfolio replay."""

import numpy as np
import pandas as pd

from .sizing import canonical_industry_bucket

IndustryInput = dict[str, str] | pd.DataFrame | None


def cap_industries(
    weights: pd.DataFrame, source: IndustryInput, limit: float
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cap by today's labels and return daily largest exposure before gross scaling.

    A missing classification is UNKNOWN. A date with no classifications has
    the same behavior as a static input without industry coverage.
    """
    peaks = np.zeros(len(weights))
    if source is None or weights.empty:
        return weights, peaks
    if isinstance(source, pd.DataFrame):
        labels = source.reindex(index=weights.index, columns=weights.columns).fillna("UNKNOWN")
        rows = labels.to_numpy()
        known = labels.ne("UNKNOWN").any(axis=1).to_numpy()
    else:
        names = [canonical_industry_bucket(source.get(s)) for s in weights.columns]
        rows = np.broadcast_to(np.array(names, dtype=object), weights.shape)
        known = np.full(
            len(weights), any(canonical_industry_bucket(v) != "UNKNOWN" for v in source.values())
        )
    arr = weights.to_numpy(dtype=float, copy=True)
    for i in np.flatnonzero(known):
        active = np.flatnonzero(arr[i] > 0)
        if not len(active):
            continue
        groups, _ = pd.factorize(rows[i, active])
        totals = np.bincount(groups, weights=arr[i, active])
        over = totals > limit + 1e-12
        if over.any():
            arr[i, active] *= np.where(over, limit / totals, 1.0)[groups]
        peaks[i] = min(limit, totals.max())
    return pd.DataFrame(arr, index=weights.index, columns=weights.columns), peaks
