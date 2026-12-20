"""Offline data diagnostics. Suggestions never fit estimators."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Analysis:
    """A serializable data profile with no original rows or class labels."""

    rows: int
    columns: int
    task: str | None
    quality_score: float
    missing: dict[str, int]
    infinite: dict[str, int]
    duplicates: int
    constants: list[str]
    target_copies: list[str]
    minority_fraction: float | None
    suggested_models: list[str]
    advice: list[str]
    validation: str
    candidates: list[str]

    feature_count: int
    dtypes: dict[str, str]
    class_balance: float | None
    invalid_target: bool

    @property
    def quality_factors(self) -> dict[str, float]:
        """Return the three fractions multiplied to obtain the quality score."""
        return {
            "usable_cells": 1
            - (sum(self.missing.values()) + sum(self.infinite.values()))
            / (self.rows * self.columns),
            "unique_rows": 1 - self.duplicates / self.rows,
            "varying_features": 1 - len(self.constants) / self.feature_count,
        }

    def summary(self) -> str:
        """Summarize the profile without displaying any source rows."""
        return (
            f"{self.rows} rows, {self.feature_count} features | "
            f"{self.task or 'unlabeled'} | Quality {self.quality_score}/100"
            + "\n"
            + "\n".join(self.advice)
        )

    def readiness(self):
        return dict(
            quality=self.quality_score,
            completeness=round(
                100 * (1 - sum(self.missing.values()) / (self.rows * self.columns)), 2
            ),
            class_balance=self.class_balance,
            invalid_target=self.invalid_target,
            **self.quality_factors,
            target_copies=self.target_copies,
            minority_fraction=self.minority_fraction,
            needs_review=bool(
                self.target_copies
                or self.invalid_target
                or self.quality_score < 100
                or self.rows < 20
                or (self.minority_fraction is not None and self.minority_fraction < 0.2)
            ),
        )

    def problems(self):
        return dict(
            missing=self.missing,
            infinite=self.infinite,
            duplicates=self.duplicates,
            constants=self.constants,
            target_copies=self.target_copies,
        )

    def solutions(self):
        return self.recommendations()

    def recommendations(self) -> list[str]:
        """Return actionable guidance in O(a) time and space for a messages."""
        return list(self.advice)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible copy in O(p+c) time and space."""
        return {**asdict(self), "quality_factors": self.quality_factors}

    def __str__(self) -> str:
        """Display the complete profile as formatted JSON."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


def read_frame(data: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read a local table without silently renaming duplicate CSV headers. O(np)."""
    if isinstance(data, pd.DataFrame):
        frame = data
    else:
        with Path(data).open(encoding="utf-8-sig", newline="") as stream:
            header = next((r for r in csv.reader(stream) if r), [])
        if len(set(header)) != len(header) or not all(header):
            raise ValueError("Use unique nonempty CSV headers")
        frame = pd.read_csv(Path(data))
    if (
        frame.empty
        or not frame.columns.is_unique
        or not all(isinstance(c, str) and c for c in frame)
    ):
        raise ValueError("Use a nonempty table with unique string headers")
    return frame


def analyze(
    data: str | Path | pd.DataFrame,
    target: str | None = None,
    *,
    task: str | None = None,
    text: str | None = None,
) -> Analysis:
    """Profile a table in expected O(np) time and space, without changing input.

    Score = 100 × usable cell share × unique row share × varying feature share.
    Model hints describe compatibility, never measured predictive performance.
    """
    from .quickstart import infer

    f = read_frame(data)
    if task not in (None, "classification", "regression"):
        raise ValueError("Choose classification or regression")
    if target is not None and target not in f:
        raise ValueError("Unknown target")
    if text is not None and (text not in f or text == target):
        raise ValueError("Choose a text feature distinct from the target")
    x = f.drop(columns=[target]) if target is not None else f
    if not len(x.columns):
        raise ValueError("Supply at least one feature")
    n, p = f.shape
    missing = {c: int(f[c].isna().sum()) for c in f}
    inf = {c: int(np.isinf(f[c]).sum()) for c in f.select_dtypes(include="number")}
    duplicates = int(f.duplicated().sum())
    constants = [c for c in x if x[c].nunique() <= 1]
    copies = []
    minority = None
    balance = None
    invalid = False
    advice = []
    if target is not None:
        y = f[target]
        task = task or infer(y)
        if missing[target] or inf.get(target) or y.nunique() < 2:
            invalid = True
            advice.append(
                "Repair missing, infinite or constant targets before training."
            )
        copies = [c for c in x if x[c].astype(object).equals(y.astype(object))]
        if copies:
            advice.append("Exclude exact target copies to prevent leakage.")
        if task == "classification" and y.notna().any():
            counts = y.value_counts(normalize=True)
            minority = float(counts[counts > 0].min())
            balance = round(100 * minority / float(counts.max()), 2)
            if y.value_counts().min() < 5:
                invalid = True
                advice.append("Collect at least five observations per class.")
            if minority < 0.2:
                advice.append("Review per-class recall and balanced class weights.")
    if sum(missing.values()):
        advice.append("Fit imputers inside each training fold.")
    if sum(inf.values()):
        advice.append("Resolve infinite values before training.")
    if duplicates:
        advice.append("Check repeated rows and group related observations.")
    if constants:
        advice.append("Review constant features before training.")
    if n < 20:
        advice.append("Collect at least 20 rows before training.")
    validation = {"classification": "stratified", "regression": "random"}.get(
        task or "", "choose a target"
    )
    score = (
        100
        * (1 - (sum(missing.values()) + sum(inf.values())) / (n * p))
        * (1 - duplicates / n)
        * (1 - len(constants) / len(x.columns))
    )
    models = ["linear", "svm_rbf"] if text else ["linear", "forest", "extra"]
    if not text and any(missing[c] for c in x):
        models.insert(0, "hist")
    advice.append(
        "Compare " + ", ".join(models) + " on training folds before choosing a model."
    )
    return Analysis(
        n,
        p,
        task,
        round(score, 2),
        missing,
        inf,
        duplicates,
        constants,
        copies,
        minority,
        models,
        advice,
        validation,
        [],
        len(x.columns),
        {c: str(f[c].dtype) for c in f},
        balance,
        invalid,
    )
