"""Resource-aware candidate selection."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from .selection import promote, protect_default

Record = dict[str, Any]


def leaderboard(rows: Iterable[Record], k: int) -> list[Record]:
    """Select top k by utility then pipeline name. O(c log(k+1)) time, O(k) space."""
    if k < 1:
        raise ValueError("Positive top-k required")
    return heapq.nsmallest(k, rows, key=lambda row: (-row["utility"], row["pipeline"]))


def halving(
    keys: list[str],
    evaluate: Callable[[str, int], Record | None],
    weights: np.ndarray,
    cls: bool,
    ram: float,
    folds: int,
    top_k: int,
    policy: str = "confidence",
    one_se: bool = True,
) -> tuple[pd.DataFrame, list[Record], list[Record]]:
    """Promote on doubling fold budgets. Worst case O(cf) fits, O(cf) log.

    Legacy halving promotes a fixed half. Confidence mode retains near ties.
    Exhaustive mode evaluates every possible fold for comparison.
    """
    baseline = evaluate("median/baseline", folds)
    if baseline is None:
        raise TimeoutError(
            "Time budget expired during reference. Increase time_budget."
        )
    log: list[Record] = []
    outcomes: list[Record] = []

    def scored(row: Record) -> Record:
        """Compute additive score components. O(1) time and space."""

        def quality(value: float) -> float:
            """Rescale MAE against reference. O(1) time and space."""
            return value if cls else 1 / (1 + value / max(baseline["cv"], 1e-10))

        gap = max(0.0, quality(row["train"]) - quality(row["cv"]))
        row["gap"] = gap
        row["se"] = float(
            row["se"] if cls else min(1.0, row["se"] / max(baseline["cv"], 1e-10))
        )
        parts = weights * np.array(
            [
                quality(row["cv"]),
                quality(row["stress"]),
                -row["est_MB"] / ram,
                -row["loss"],
                -gap,
            ]
        )
        return dict(
            **row,
            utility=float(parts.sum()),
            components=parts.tolist(),
            stress_damage=(row["cv"] - row["stress"]) * (1 if cls else -1),
        )

    active = keys
    budget = folds if policy == "exhaustive" else 1
    while active:
        valid = []
        for key in active:
            row = evaluate(key, budget)
            if row is None:
                log.append(
                    dict(pipeline=key, folds=budget, status="invalid training subset")
                )
            else:
                valid.append(scored(row))
        if not valid:
            raise ValueError(
                "No valid candidate completed. Increase time_budget or check folds."
            )
        final = budget == folds
        ranked = leaderboard(valid, len(valid))
        keep = ranked if final else promote(ranked, policy, budget * 2 >= folds)
        if (
            policy == "confidence"
            and not final
            and budget * 2 < folds
            and len(keep) < len(valid)
        ):
            keep.append(next(r for r in ranked if r not in keep))
        if policy == "confidence":
            keep.extend(r for r in ranked if "@" not in r["pipeline"] and r not in keep)
        promoted = {row["pipeline"] for row in keep}
        for row in valid:
            passed = row["pipeline"] in promoted
            status = "final" if final else "promoted" if passed else "eliminated"
            log.append(
                dict(
                    pipeline=row["pipeline"],
                    folds=budget,
                    status=status,
                    utility=row["utility"],
                    cv=row["cv"],
                )
            )
            if final or not passed:
                outcomes.append(dict(**row, status=status))
        if final:
            break
        active = [row["pipeline"] for row in keep]
        budget = min(folds, budget * 2)
    outcomes.append(dict(**scored(baseline), status="reference"))
    eligible = [r for r in outcomes if r["status"] != "eliminated"]
    complete = leaderboard(eligible, len(eligible))
    if policy != "legacy":
        complete = protect_default(complete, cls, one_se)
    board = complete[:top_k]
    ordered = complete + [r for r in outcomes if r["status"] == "eliminated"]
    return pd.DataFrame(ordered), log, board
