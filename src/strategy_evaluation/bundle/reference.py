"""Loader for read-only SAA live_reference_bundle & production_feeds_catalog.json."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from strategy_evaluation._normalize import is_finite_number, normalize_date_index
from strategy_evaluation._parquet import read_parquet_frame
from strategy_evaluation.contracts._json import loads_strict_json

DEFAULT_BUNDLE_TTL_DAYS = 30
ENV_BUNDLE_DIR = "STRATEGY_EVAL_BUNDLE_DIR"


class BundleMissingError(FileNotFoundError):
    """Raised when live_reference_bundle is required but missing."""


@dataclass(frozen=True)
class ReferenceBundle:
    bundle_dir: Path
    live_engine_returns: pd.DataFrame
    pit_factors_5f: pd.DataFrame
    production_feeds_catalog: frozenset[str]
    bundle_meta: dict[str, Any]
    age_days: int
    is_stale: bool

    @property
    def bundle_version(self) -> str:
        return str(self.bundle_meta.get("bundle_version", "unknown"))


def _read_table(base_dir: Path, stem: str) -> pd.DataFrame:
    pq = base_dir / f"{stem}.parquet"
    csv = base_dir / f"{stem}.csv"
    if pq.exists():
        df = read_parquet_frame(pq)
    elif csv.exists():
        df = pd.read_csv(csv)
    else:
        raise BundleMissingError(
            f"Missing {stem}.parquet (or .csv) in reference bundle directory: {base_dir}"
        )
    if df.columns.has_duplicates:
        dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValueError(f"Reference bundle table {stem!r} contains duplicate column names: {dup_cols}")
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = normalize_date_index(df.index)
    if df.index.isna().any():
        raise ValueError(f"Reference bundle table {stem!r} contains unparseable/NaT date index values")
    df = df.sort_index()
    return df[~df.index.duplicated(keep="last")]


def load_reference_bundle(
    bundle_dir: str | Path | None = None,
    *,
    now: datetime | None = None,
    ttl_days: int = DEFAULT_BUNDLE_TTL_DAYS,
) -> ReferenceBundle:
    """Load read-only live_reference_bundle exported by SAA Paper CI."""
    if not is_finite_number(ttl_days) or int(float(ttl_days)) != float(ttl_days) or int(float(ttl_days)) < 0:
        raise ValueError(f"ttl_days must be an integer >= 0, got {ttl_days!r}")
    ttl_days = int(ttl_days)
    resolved = bundle_dir or os.environ.get(ENV_BUNDLE_DIR)
    if not resolved:
        raise BundleMissingError(
            f"Reference bundle directory not provided. Pass --bundle-dir or set {ENV_BUNDLE_DIR}."
        )
    path = Path(resolved)
    if not path.exists():
        raise BundleMissingError(f"Reference bundle directory does not exist: {path}")

    meta_path = path / "bundle_meta.json"
    if not meta_path.exists():
        raise BundleMissingError(f"Missing bundle_meta.json in {path}")
    meta = loads_strict_json(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"bundle_meta.json root must be a JSON object, got {type(meta).__name__}")

    feeds_path = path / "production_feeds_catalog.json"
    if feeds_path.exists():
        feeds_raw = loads_strict_json(feeds_path.read_text(encoding="utf-8"))
        if not isinstance(feeds_raw, dict):
            raise ValueError(
                f"production_feeds_catalog.json root must be a JSON object, got {type(feeds_raw).__name__}"
            )
        raw_feeds_list = feeds_raw.get("feeds")
        if raw_feeds_list is None:
            raw_feeds_list = []
        elif not isinstance(raw_feeds_list, list):
            raise ValueError(
                f"production_feeds_catalog.json 'feeds' must be a JSON list, got {type(raw_feeds_list).__name__}"
            )
        feeds = frozenset(str(x) for x in raw_feeds_list)
    else:
        raw_feeds_list = meta.get("production_feeds")
        if raw_feeds_list is None:
            raw_feeds_list = []
        elif not isinstance(raw_feeds_list, list):
            raise ValueError(
                f"bundle_meta.json 'production_feeds' must be a JSON list, got {type(raw_feeds_list).__name__}"
            )
        feeds = frozenset(str(x) for x in raw_feeds_list)

    live_returns = _read_table(path, "live_engine_returns")
    pit_factors = _read_table(path, "pit_factors_5f")

    generated_raw = meta.get("generated_at")
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    if generated_raw is not None and str(generated_raw).strip():
        try:
            gen_dt = datetime.fromisoformat(str(generated_raw).strip().replace("Z", "+00:00"))
            if gen_dt.tzinfo is None:
                gen_dt = gen_dt.replace(tzinfo=timezone.utc)
            if gen_dt > ref_now + timedelta(days=1):
                # Future-dated bundle timestamp cannot bypass staleness checks
                age_days = ttl_days + 1
                is_stale = True
            else:
                age_days = max(0, (ref_now - gen_dt).days)
                is_stale = age_days > ttl_days
        except ValueError:
            age_days = ttl_days + 1
            is_stale = True
    else:
        age_days = ttl_days + 1
        is_stale = True

    return ReferenceBundle(
        bundle_dir=path,
        live_engine_returns=live_returns,
        pit_factors_5f=pit_factors,
        production_feeds_catalog=feeds,
        bundle_meta=meta,
        age_days=age_days,
        is_stale=is_stale,
    )
