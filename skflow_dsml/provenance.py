"""Repeatable, chunk-independent data identity and runtime metadata."""

import hashlib
import json
import platform
from importlib.metadata import version
from typing import Any

import pandas as pd

__version__ = "1.0.0"


def environment() -> dict[str, Any]:
    """Record library and platform versions. O(p) time and space for p packages."""
    return dict(
        python=platform.python_version(),
        system=platform.platform(),
        skflow=__version__,
        packages={
            p: version(p)
            for p in (
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "joblib",
                "threadpoolctl",
            )
        },
    )


def fingerprint(frame: pd.DataFrame, chunk_size: int = 4096) -> str:
    """SHA-256 typed schema, index and ordered scalar rows.

    O(B) time for B encoded bytes, O(k*p + L) extra space for k rows,
    p columns and largest serialized row L. Intended for scalar CSV-like data.
    """
    if chunk_size < 1:
        raise ValueError("Positive chunk size required")
    schema = [(str(c), str(t)) for c, t in frame.dtypes.items()]
    h = hashlib.sha256(
        json.dumps(
            [schema, str(frame.index.dtype), frame.index.names], default=str
        ).encode()
    )
    for start in range(0, len(frame), chunk_size):
        batch = frame.iloc[start : start + chunk_size]
        for row in batch.itertuples(index=True, name=None):
            h.update(repr(tuple((type(v).__name__, v) for v in row)).encode())
            h.update(b"\n")
    return h.hexdigest()
