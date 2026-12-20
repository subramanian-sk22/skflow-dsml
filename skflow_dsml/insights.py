"""Descriptive checks and explicit, row-local transformations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .analysis import analyze, read_frame

Table = pd.DataFrame | str | Path


def leakage_check(
    data: Table, target: str, *, threshold: float = 0.98
) -> dict[str, Any]:
    """Flag suspicious associations. Review availability at prediction time."""
    if not 0 < threshold <= 1:
        raise ValueError("Use a correlation threshold in (0,1]")
    f = read_frame(data)
    report = analyze(f, target)
    ids = []
    proxies = []
    correlations = {}
    for c in f.drop(columns=target):
        x = f[c]
        if x.nunique() >= 0.95 * len(f) and (
            re.search(r"(^|[_ ])(id|uuid|index|key)($|[_ ])", c, re.I)
            or (
                not pd.api.types.is_numeric_dtype(x)
                and x.astype(str).str.len().median() < 40
            )
        ):
            ids.append(c)
        if c in report.target_copies:
            continue
        pair = f[[c, target]].dropna()
        if (
            len(pair) < max(10, 0.8 * len(f))
            or pair[c].nunique() < 2
            or pair[target].nunique() < 2
        ):
            continue
        if (
            pair[c].nunique() <= len(pair) // 5
            and pair.groupby(c, observed=True)[target].nunique().max() == 1
        ):
            proxies.append(c)
        if all(pd.api.types.is_numeric_dtype(pair[k]) for k in pair):
            r = pair[c].astype(float).corr(pair[target].astype(float))
            if abs(r) >= threshold:
                correlations[c] = float(r)
    return dict(
        copies=report.target_copies,
        identifiers=ids,
        proxies=proxies,
        correlations=correlations,
        review=bool(ids or proxies or correlations or report.target_copies),
    )


def clean(
    data: Table,
    *,
    target: str | None = None,
    apply: bool = False,
    deduplicate: bool = False,
) -> Any:
    """Suggest repairs or apply stateless cleaning."""
    f = read_frame(data)
    report = analyze(f, target)
    if not apply:
        if deduplicate:
            raise ValueError("Deduplication requires apply=True")
        outliers = {}
        for c in f.select_dtypes(include="number"):
            if c == target:
                continue
            x = f[c].replace([np.inf, -np.inf], np.nan).dropna()
            if len(x):
                lo, hi = x.quantile([0.25, 0.75])
                outliers[c] = int(
                    (~x.between(lo - 1.5 * (hi - lo), hi + 1.5 * (hi - lo))).sum()
                )
        return dict(
            report=report.to_dict(),
            iqr_outliers=outliers,
            advice="Check extremes. Impute inside training folds.",
        )
    result = f.copy()
    for c in f:
        if c == target:
            continue
        if pd.api.types.is_numeric_dtype(f[c]):
            result[c] = f[c].replace([np.inf, -np.inf], np.nan)
        else:
            result[c] = f[c].map(
                lambda v: (v.strip() or np.nan) if isinstance(v, str) else v
            )
    return result.drop_duplicates() if deduplicate else result


def engineer(
    data: Table, *, target: str | None = None, dates: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Add deterministic features without estimating parameters across rows."""
    f = read_frame(data)
    if target is not None and target not in f:
        raise ValueError("Unknown target")
    out = f.copy()

    def add(name, values):
        if name in out:
            raise ValueError(f"Feature already exists: {name}")
        out[name] = values

    for c in f:
        if c == target:
            continue
        if c in dates or pd.api.types.is_datetime64_any_dtype(f[c]):
            t = pd.to_datetime(f[c], utc=True, errors="raise")
            for part in ("year", "month", "dayofweek", "hour"):
                add(f"{c}__{part}", getattr(t.dt, part))
        elif pd.api.types.is_numeric_dtype(f[c]):
            x = f[c].astype(float)
            add(c + "__log", np.sign(x) * np.log1p(x.abs()))
        else:
            add(c + "__length", f[c].astype("string").str.len().astype(float))
    if set(dates) - set(f) or target in dates:
        raise ValueError("Specify date features only")
    return out


def drift_check(
    reference: Table, incoming: Table, *, threshold: float = 0.2
) -> dict[str, Any]:
    """Compare numeric KS distance and categorical total variation."""
    a, b = read_frame(reference), read_frame(incoming)
    if set(a) != set(b) or not 0 < threshold <= 1:
        raise ValueError("Match schemas and use a threshold in (0,1]")
    result = {}
    for c in a:
        x, y = a[c].dropna(), b[c].dropna()
        missing = abs(float(a[c].isna().mean() - b[c].isna().mean()))
        if x.empty or y.empty:
            distance = 0.0
        elif all(pd.api.types.is_numeric_dtype(s) for s in (x, y)):
            distance = float(
                ks_2samp(x.astype(float), y.astype(float), method="asymp").statistic
            )
        else:
            p, q = (s.astype(str).value_counts(normalize=True) for s in (x, y))
            distance = float(p.sub(q, fill_value=0).abs().sum() / 2)
        result[c] = dict(
            distance=distance,
            missing_change=missing,
            flagged=max(distance, missing) >= threshold,
        )
    return result
