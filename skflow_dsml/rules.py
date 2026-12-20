"""Shared feature contracts for training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rules:
    """Inclusive numeric ranges, categorical allowlists and mandatory fields."""

    ranges: dict[str, Sequence[float]]
    allowed: dict[str, Sequence[Any]]
    required: Sequence[str]

    def check(self, frame: pd.DataFrame) -> None:
        """Validate fields. O(np+a) time, O(n+a) scratch for a allowed values."""
        if isinstance(self.required, str) or not (
            set(self.ranges) | set(self.allowed) | set(self.required)
        ) <= set(frame):
            raise ValueError("Rules must name input features")
        for name in self.required:
            s = frame[name]
            if s.isna().any() or s.astype(str).str.strip().eq("").any():
                raise ValueError(
                    f"{name} is required. Fill blanks in {len(frame)} rows."
                )
        for col, bounds in self.ranges.items():
            if (
                len(bounds) != 2
                or not np.isfinite(bounds).all()
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"Invalid bounds for {col}")
            if not pd.to_numeric(frame[col]).dropna().between(*bounds).all():
                raise ValueError(
                    f"{col} outside allowed range {bounds}. Check {len(frame)} rows."
                )
        for col, values in self.allowed.items():
            if (
                isinstance(values, str)
                or not values
                or not frame[col].dropna().isin(values).all()
            ):
                raise ValueError(
                    f"{col} outside allowed categories. Check {len(frame)} rows."
                )


def normalize(frame: pd.DataFrame, nums: Sequence[str]) -> pd.DataFrame:
    """Convert numeric features and trim strings. O(np) time and output space."""
    f = frame.copy()
    numeric = set(nums)
    for c in f:
        if c in numeric:
            f[c] = pd.to_numeric(f[c], errors="raise").astype(float)
            if np.isinf(f[c]).any():
                raise ValueError(f"Nonfinite feature {c}")
        else:
            f[c] = (
                f[c]
                .astype(object)
                .map(lambda z: str(z).strip() or np.nan if pd.notna(z) else np.nan)
                .astype(object)
            )
    return f
