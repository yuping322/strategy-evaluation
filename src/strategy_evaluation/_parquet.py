"""Local Parquet input for the CLI and reference bundles."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from strategy_evaluation.contracts._json import loads_strict_json


def read_parquet_frame(path: Path) -> pd.DataFrame:
    """Read flat files without the dataset scanner's background I/O pool."""
    if not path.is_file():
        # Keep dataset partition discovery and errors for non-file inputs.
        return pd.read_parquet(path)
    with pq.ParquetFile(path, pre_buffer=False) as source:
        table = source.read(use_threads=False, use_pandas_metadata=True)
    frame = table.to_pandas(use_threads=False)
    # pandas stores DataFrame.attrs separately from Arrow's dtype/index metadata.
    metadata = table.schema.metadata or {}
    if b"PANDAS_ATTRS" in metadata:
        frame.attrs = loads_strict_json(metadata[b"PANDAS_ATTRS"].decode("utf-8"))
    return frame
