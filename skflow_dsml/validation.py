"""Holdout isolation and fold construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

Pair = tuple[np.ndarray, np.ndarray]


def group_codes(values: pd.Series) -> np.ndarray:
    """Map IDs to dense integers by hash table. Expected O(n) time, O(n+g) space."""
    if values.isna().any() or values.astype(str).str.strip().eq("").any():
        raise ValueError("Missing or empty groups")
    lookup: dict[object, int] = {}
    codes = np.fromiter((lookup.setdefault(v, len(lookup)) for v in values), dtype=int)
    if len(lookup) < 4:
        raise ValueError("Need at least four groups")
    return codes


def check_split(
    train: np.ndarray,
    valid: np.ndarray,
    groups: np.ndarray | None = None,
    ticks: np.ndarray | None = None,
    gap: int = 0,
) -> None:
    """Check positional, group and time isolation. Expected O(n) time and space."""
    if not train.size or not valid.size or not set(train).isdisjoint(valid):
        raise ValueError("Empty or overlapping split")
    if groups is not None and not set(groups[train]).isdisjoint(groups[valid]):
        raise ValueError("Group leakage")
    if ticks is not None and ticks[train].max() + gap >= ticks[valid].min():
        raise ValueError("Chronological leakage")


def partition(
    frame: pd.DataFrame,
    y: pd.Series,
    cls: bool,
    group: str | None,
    time_col: str | None,
    seed: int,
    gap: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[Pair]]:
    """Return global holdout indices and three development-relative folds.

    Group assignment uses shuffled group IDs and a dense lookup, expected O(n+g).
    Time folds expand over sorted unique timestamps, O(n log n). Random
    stratification costs at most O(n log n). All use O(n) space for fixed folds.
    """
    idx = np.arange(len(frame))
    groups = ticks = None
    if group is not None and time_col is not None:
        raise ValueError("Choose group or time_col")
    if not isinstance(gap, int) or gap < 0 or (gap and time_col is None):
        raise ValueError("Use a nonnegative time gap with time_col")
    if group is not None:
        groups = group_codes(frame[group])
        count = int(groups.max()) + 1
        order = np.random.default_rng(seed).permutation(count)
        assignment = np.empty(count, dtype=int)
        cut = max(1, count // 5)
        assignment[order[:cut]] = -1
        assignment[order[cut:]] = np.arange(count - cut) % 3
        part = assignment[groups]
        train, test = idx[part >= 0], idx[part < 0]
        folds = [
            (np.flatnonzero(part[train] != i), np.flatnonzero(part[train] == i))
            for i in range(3)
        ]
    elif time_col is not None:
        times = pd.to_datetime(frame[time_col], utc=True, errors="raise")
        if times.isna().any() or times.nunique() < 5:
            raise ValueError("Need five distinct complete timestamps")
        ticks = pd.factorize(times, sort=True)[0]
        order = np.argsort(ticks, kind="stable")
        cut = int((ticks.max() + 1) * 0.8)
        if cut - gap < 4:
            raise ValueError("Insufficient time history for gap")
        train = order[ticks[order] < cut - gap]
        test = order[ticks[order] >= cut]
        dev = ticks[train]
        folds = [
            (
                np.flatnonzero(dev <= a[-1]),
                np.flatnonzero((dev >= b[0]) & (dev <= b[-1])),
            )
            for a, b in TimeSeriesSplit(3, gap=gap).split(np.arange(cut - gap))
        ]
    else:
        train, test = train_test_split(
            idx, test_size=0.2, random_state=seed, stratify=y if cls else None
        )
        cv = (StratifiedKFold if cls else KFold)(3, shuffle=True, random_state=seed)
        folds = list(cv.split(train, y.iloc[train]))
    classes = y.nunique()
    for left, right in [(train, test)] + [(train[a], train[b]) for a, b in folds]:
        check_split(left, right, groups, ticks, gap)
        if cls and any(y.iloc[part].nunique() != classes for part in (left, right)):
            raise ValueError("Every classification split needs all classes")
    return train, test, folds
