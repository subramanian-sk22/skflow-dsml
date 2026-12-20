"""Full-row fold racing. Earlier stage scores are reused without refitting."""

from __future__ import annotations

from typing import Any, Callable

Row = dict[str, Any]


def anchors(keys: list[str]) -> set[str]:
    """Find the untuned linear and forest controls. O(c) time and space."""
    protected = set(keys) & {"median/linear", "median/forest", "mean/linear"}
    if not protected:
        protected.update([k for k in keys if "@" not in k][:1])
    return protected


def race(
    keys: list[str],
    evaluate: Callable[[str, int], Row | None],
    cls: bool,
    ensemble: bool,
    min_class: int = 0,
    adaptive: bool = False,
) -> tuple[list[str], list[Row]]:
    """Advance plausible candidates, keeping complete fold scores. O(c log c) ordering.

    Each live candidate receives one additional full training fold per round.
    Boundaries are development heuristics, not confidence intervals.
    """
    protected = anchors(keys)
    events = []
    bands = (0.10, 0.06) if cls and min_class >= 20 else (0.15, 0.10)
    for fold, band in enumerate(bands, 1):
        scored = {}
        for key in keys:
            row = evaluate(key, fold)
            if row is not None:
                scored[key] = row["cv"]
        if not scored:
            raise ValueError("No candidate completed. Check RAM and training rows.")
        ranked = sorted(scored, key=lambda k: scored[k] * (-1 if cls else 1))
        best = scored[ranked[0]]
        tolerance = band if cls else band * max(abs(best), 1e-10)
        if adaptive:
            # Avoid pruning near-ties on a noisy fold just because of rank.
            cutoff = ranked[(len(ranked) - 1) // 2]
            floor = 0.04 if cls else 0.05 * abs(best)
            tolerance = min(tolerance, max(floor, abs(scored[cutoff] - best)))
        keep = {
            k for k in ranked if abs(scored[k] - best) <= tolerance or k in protected
        }
        if ensemble:
            keep.update(ranked[:3])
        for key in keys:
            status = (
                "invalid training subset"
                if key not in scored
                else "eliminated outside fold margin"
                if key not in keep
                else "protected default"
                if key in protected
                else "promoted"
            )
            events.append(
                dict(
                    pipeline=key,
                    folds=fold,
                    cv=scored.get(key),
                    status=status,
                    margin=float(tolerance),
                )
            )
        keys = [k for k in keys if k in keep]
    return keys, events
