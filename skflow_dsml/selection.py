"""Deterministic promotion, selection and validation-only soft voting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .registry import REGISTRY

Row = dict[str, Any]


def family(key: str) -> str:
    """Extract family, e.g. median/forest@1 maps to forest."""
    return key.split("/")[1].split("@")[0]


def promote(rows: list[Row], policy: str, final_round: bool) -> list[Row]:
    """Keep plausible challengers and one wildcard. O(c) after sorting."""
    if policy == "legacy":
        return rows[: (len(rows) + 1) // 2]
    if policy == "exhaustive":
        return rows
    best = rows[0]
    keep = []
    rejected = []
    for row in rows:
        margin = np.hypot(row["se"], best["se"])
        if best["utility"] - row["utility"] <= margin:
            keep.append(row)
        else:
            rejected.append(row)
    if final_round and rejected:
        keep.append(rejected[0])
    return keep


def choose(rows: list[Row]) -> list[Row]:
    """Prefer lower complexity within one SE of the utility leader. O(c)."""
    best = rows[0]
    close = [
        r
        for r in rows
        if r["utility"] >= best["utility"] - best["se"] and r["status"] == "final"
    ]
    if not close or best["status"] == "reference":
        return rows
    simple = min(
        close,
        key=lambda r: (
            REGISTRY[family(r["pipeline"])].complexity,
            r["est_MB"],
            -r["utility"],
        ),
    )
    return [simple] + [r for r in rows if r is not simple]


class SoftVote:
    """Combine three fitted predictors with aligned class probabilities."""

    def __init__(self, members: list[Pipeline]) -> None:
        """Use the fitted class order from the first pipeline."""
        self.members = members
        self.classes_ = members[0].classes_

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """Average probabilities in O(3Q) time for Q prediction cost."""
        return np.mean([m.predict_proba(x) for m in self.members], axis=0)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Choose the most probable class."""
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


def protect_default(rows: list[Row], cls: bool, one_se: bool) -> list[Row]:
    """Require a paired fold advantage over the best untuned finalist. O(cf)."""
    finalists = [r for r in rows if r["status"] == "final"]
    defaults = [r for r in finalists if "@" not in r["pipeline"]]
    if not defaults:
        return rows
    sign = 1 if cls else -1
    default = max(defaults, key=lambda r: sign * r["cv"])
    best = max(finalists, key=lambda r: sign * r["cv"])
    diff = sign * (np.asarray(best["scores"]) - np.asarray(default["scores"]))
    margin = float(diff.std(ddof=1) / np.sqrt(len(diff))) if one_se else 0.0
    winner = best if diff.mean() > margin else default
    winner["decision"] = dict(
        default=default["pipeline"],
        challenger=best["pipeline"],
        improvement=float(diff.mean()),
        margin=margin,
    )
    return [winner] + [r for r in rows if r is not winner]
