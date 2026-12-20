"""Holdout audit and CPU numerical diagnostics."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


def audit_groups(
    groups: pd.Series, actual: np.ndarray, pred: np.ndarray, cls: bool, minimum: int
) -> dict[str, Any]:
    """Aggregate holdout error by group. Expected O(n) time and O(n+g) space."""
    if minimum < 2 or not len(groups) == len(actual) == len(pred):
        raise ValueError("Invalid group threshold or length")
    errors = actual != pred if cls else np.abs(actual - pred)
    table = pd.DataFrame({"name": groups.to_numpy(), "error": errors})
    stats = table.groupby("name", sort=False, dropna=True).error.agg(
        ["size", "mean", "std"]
    )
    rows: list[dict[str, Any]] = [
        dict(group=str(name), n=int(n), error=float(e), sd=float(sd))
        for name, n, e, sd in stats.itertuples()
        if n >= minimum and str(name).strip()
    ]
    from statistics import NormalDist

    z = NormalDist().inv_cdf(0.975)
    for row in rows:
        n, mean = row["n"], row["error"]
        sd = row.pop("sd")
        if cls:
            factor = 1 + z * z / n
            center = (mean + z * z / (2 * n)) / factor
            radius = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / factor
        else:
            center = mean
            radius = z * sd / math.sqrt(n)
        row["ci95"] = [
            max(0.0, center - radius),
            min(1.0, center + radius) if cls else center + radius,
        ]
    rates = [r["error"] for r in rows]
    return dict(
        metric="error_rate" if cls else "MAE",
        groups=rows,
        omitted_rows=len(groups) - sum(r["n"] for r in rows),
        gap=max(rates) - min(rates) if len(rates) > 1 else None,
    )


def _array(value: Any) -> np.ndarray:
    """Convert numeric arrays or tensor-like objects. O(n) time and scratch."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    if a.dtype.kind not in "buif" or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected finite nonempty numeric data")
    return a


def check_batch(
    x: Any,
    y: Any,
    *,
    shape: Sequence[int] | None = None,
    gradients: Iterable[Any] | None = None,
    max_norm: float | None = None,
    min_norm: float = 0.0,
) -> dict[str, Any]:
    """Validate sample shape, finite values and global gradient L2 norm.

    O(N) time for N total scalar entries, O(M) scratch for largest array M.
    Scale before squaring to avoid unnecessary overflow.
    """
    x, y = _array(x), _array(y)
    if (
        not x.ndim
        or not y.ndim
        or len(x) != len(y)
        or (shape is not None and x.shape[1:] != tuple(shape))
    ):
        raise ValueError("Batch dimensions or sample shape mismatch")
    if (
        not math.isfinite(min_norm)
        or min_norm < 0
        or (
            max_norm is not None
            and (not math.isfinite(max_norm) or max_norm < min_norm)
        )
    ):
        raise ValueError("Invalid norm bounds")
    norm = None
    if gradients is not None:
        for grad in gradients:
            a = _array(grad).astype(float)
            scale = float(np.abs(a).max())
            size = scale * float(np.linalg.norm(a / scale)) if scale else 0.0
            norm = math.hypot(norm or 0.0, size)
        if (
            norm is None
            or not math.isfinite(norm)
            or norm < min_norm
            or (max_norm is not None and norm > max_norm)
        ):
            raise ValueError("Missing, nonfinite or out-of-range gradients")
    elif min_norm or max_norm is not None:
        raise ValueError("Supply gradients for norm checks")
    return dict(samples=len(x), shape=x.shape[1:], gradient_norm=norm)


def expected(actual: np.ndarray, pred: np.ndarray, cls: bool) -> dict[str, Any]:
    """Holdout score and approximate interval. O(n log n) time, O(n) space."""
    from scipy.stats import t
    from sklearn.metrics import f1_score, recall_score

    if not cls:
        errors = np.abs(actual - pred)
        mean = float(errors.mean())
        half = float(
            t.ppf(0.975, len(errors) - 1) * errors.std(ddof=1) / np.sqrt(len(errors))
        )
        return dict(
            score=mean,
            ci95=[max(0.0, mean - half), mean + half],
            method="holdout MAE t",
        )
    labels, counts = np.unique(actual, return_counts=True)
    recall = recall_score(actual, pred, labels=labels, average=None, zero_division=0)
    z = 1.959963984540054
    center = (counts * recall + z * z / 2) / (counts + z * z)
    half = z * np.sqrt(counts * recall * (1 - recall) + z * z / 4) / (counts + z * z)
    return dict(
        score=float(recall.mean()),
        ci95=[
            max(0.0, float((center - half).mean())),
            min(1.0, float((center + half).mean())),
        ],
        method="holdout mean Wilson bounds",
        recall=dict(zip(map(str, labels), map(float, recall))),
        macro_f1=float(f1_score(actual, pred, average="macro", zero_division=0)),
    )
