"""Summarize diagnostics and replay promotion rules without any new model fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.diagnose import CLEAN
from benchmarks.run import ALL

Row = dict[str, Any]


def replay(data: Row, first: float, second: float) -> tuple[int, int]:
    """Compare elimination with all CV scores already frozen on development splits."""
    matches = used = 0
    for r in data["runs"]:
        scores = r["scores"]
        live = list(scores)
        for folds, band in enumerate([first, second], 1):
            used += len(live)
            q = {
                k: float(np.mean(scores[k][:folds])) * (1 if data["cls"] else -1)
                for k in live
            }
            lead = max(q.values())
            gap = band * (1 if data["cls"] else max(abs(lead), 1e-10))
            live = [
                k
                for k in live
                if q[k] >= lead - gap
                or k in {"median/linear", "median/forest", "mean/linear"}
            ]
        used += len(live)
        quality = {
            k: float(np.mean(scores[k])) * (1 if data["cls"] else -1) for k in live
        }
        base = max((k for k in live if "@" not in k), key=lambda k: quality[k])
        best = max(live, key=lambda k: quality[k])
        se = float(np.std(np.subtract(scores[best], scores[base]), ddof=1) / np.sqrt(3))
        matches += (best if quality[best] - quality[base] > se else base) == r["full"]
    return matches, used


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    root = p.parse_args().directory

    def read(n: str, m: str) -> Row:
        return json.loads((root / f"{n}-{m}.json").read_text())

    summary = {}
    changes = {}
    excluded = []
    for name in ALL:
        data = read(name, "diagnose")
        rows = data["runs"]
        scale = 100 if data["cls"] else 1

        def corr(key: str) -> float | None:
            a = [r[key] for r in rows if r[key] is not None]
            return round(float(np.mean(a)), 4) if a else None

        summary[name] = dict(
            rho20=corr("0.2"),
            rho50=corr("0.5"),
            repeat=sum(r["alt"] == r["full"] for r in rows),
            agreement=sum(r["agreement"] for r in rows),
            regret=round(float(np.mean([r["regret"] for r in rows])) * scale, 4),
        )
        for r in rows:
            excluded.extend(
                dict(data=name, seed=r["seed"], fold=r["fold"], **e)
                for e in r["eliminations"]
            )
        if name in CLEAN:
            old = [read(name, m)["runs"] for m in ("v05", "v06")]
            changes[name] = dict(
                models=[[a["key"], b["key"], c["key"]] for a, b, c in zip(*old, rows)]
            )
            for m in ("mask", "one_se", "indicators", "rare"):
                other = read(name, m)["runs"]
                changes[name][m] = float(
                    np.mean([a["score"] - b["score"] for a, b in zip(other, rows)])
                ) * (100 if data["cls"] else -1)
    trade = []
    for first, second in [
        (0.0, 0.0),
        (0.1, 0.05),
        (0.15, 0.10),
        (0.2, 0.15),
        (1.0, 100.0),
    ]:
        pairs = [replay(read(n, "diagnose"), first, second) for n in CLEAN]
        trade.append(
            [first, second, sum(a for a, _ in pairs), sum(b for _, b in pairs)]
        )
    for key, value in [
        ("summary", summary),
        ("eliminated", excluded),
        ("ablation", changes),
        ("trade", trade),
    ]:
        (root / (key + ".json")).write_text(json.dumps(value, indent=2))
    print("Eliminations", len(excluded), "replay", trade)


if __name__ == "__main__":
    main()
