"""Dataset preparation and compatibility methods."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .predictor import Predictor
from .study import Study


def read_csv(path: str | Path, **kwargs: Any) -> Dataset:
    """Read a local CSV into an independent dataset."""
    return Dataset(pd.read_csv(Path(path), **kwargs))


class Dataset:
    """DataFrame wrapper with explicit cleaning policies."""

    def __init__(self, frame: pd.DataFrame) -> None:
        """Copy the frame in O(np) time and space."""
        self.frame = frame.copy(deep=True)

    def inspect(self) -> None:
        """Print a descriptive summary."""
        f = self.frame
        print(
            f"{len(f)} rows | {len(f.columns)} columns | "
            f"{f.duplicated().sum()} repeated rows"
        )
        print(
            f.describe(include="all")
            .T.join(f.isna().sum().rename("missing"))
            .to_string()
        )

    def set_index(self, key: str) -> Dataset:
        """Return an indexed copy after integrity checks."""
        if self.frame[key].isna().any():
            raise ValueError("Index contains missing values")
        return Dataset(self.frame.set_index(key, verify_integrity=True))

    def clean(
        self, mode: str = "auto", *, drop: Sequence[str] = (), deduplicate: bool = False
    ) -> Dataset | dict[str, Any]:
        """Trim, explicitly remove or suggest. Expected O(np) time and space."""
        f = self.frame
        if mode == "suggest":
            return dict(
                missing=f.isna().sum().to_dict(),
                repeated=int(f.duplicated().sum()),
                constant=list(f.columns[f.nunique() <= 1]),
                advice="Review IDs and repeats. Impute within training folds.",
            )
        if mode == "manual":
            f = f.drop(columns=list(drop))
            if deduplicate:
                f = f.drop_duplicates()
        elif mode == "auto":
            if drop or deduplicate:
                raise ValueError("Use manual mode for removal")
            f = f.copy()
            for col in f.select_dtypes(include=["object", "string"]):
                f[col] = f[col].map(
                    lambda v: (v.strip() or np.nan) if isinstance(v, str) else v
                )
        else:
            raise ValueError("Choose auto, manual or suggest")
        return Dataset(f)

    def workflow(
        self, target: str, task: str, history: str | Path | None = None, **options: Any
    ) -> Study:
        """Create one study for preview, comparison and final training."""
        return Study(self.frame, target, task, history, **options)

    def recommend(
        self, target: str, task: str, history: str | Path | None = None, **options: Any
    ) -> pd.DataFrame:
        """Preview the plan without fitting."""
        return Study(self.frame, target, task, history, **options).plan()

    def cleaning_impact(
        self, target: str, task: str, history: str | Path | None = None, **options: Any
    ) -> pd.DataFrame:
        """Compare cleaning strategies and their fold budgets."""
        options.setdefault("policy", "exhaustive")
        return Study(self.frame, target, task, history, **options).compare()

    def train(
        self, target: str, task: str, history: str | Path | None = None, **options: Any
    ) -> Predictor:
        """Select a pipeline and score the held-out partition."""
        return Study(self.frame, target, task, history, **options).run()
