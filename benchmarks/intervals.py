"""Report only. Use the existing paired test for decisions, plus corrected intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t

from benchmarks.additional import EXTRA
from benchmarks.confirm import VERSIONS
from benchmarks.run import REAL, STRESS, delta, path, samples

Row = dict[str, Any]


def compare(current: Row, old: Row) -> Row:
    """Preserve seed-mean decisions. Compute the corrected repeated-CV t interval."""
    ordinary, decision = delta(samples(current), samples(old), current["cls"])
    diff = np.array(
        [
            a["score"] - b["score"]
            for a, b in zip(current["runs"], old["runs"], strict=True)
        ]
    ) * (100 if current["cls"] else -1)
    n = current["rows"]
    ratio = (n // 2) / (n - n // 2)
    width = float(
        t.ppf(0.975, len(diff) - 1)
        * diff.std(ddof=1)
        * np.sqrt(1 / len(diff) + (ratio + 1 / ratio) / 2)
    )
    mean = float(diff.mean())
    corrected = "tie" if abs(mean) <= width + 1e-12 else ("win" if mean > 0 else "loss")
    flag = " fragile" if decision == "win" and corrected != "win" else ""
    return dict(
        original=ordinary,
        decision=decision,
        corrected=corrected,
        interval=f"[{mean - width:+.3f}, {mean + width:+.3f}]{flag}",
    )


def stats(root: Path, name: str) -> Row:
    """Align outer observations and measure holdout regret in native units."""
    data = {m: json.loads(path(root, name, m).read_text()) for m in VERSIONS}
    cur = data["v08"]
    means = {m: float(samples(v).mean()) for m, v in data.items()}
    pairs = list(zip(cur["runs"], data["full"]["runs"], strict=True))
    gaps = [(b["score"] - a["score"]) * (100 if cur["cls"] else -1) for a, b in pairs]
    return dict(
        metric="BA" if cur["cls"] else "MAE",
        means=means,
        comparisons={m: compare(cur, data[m]) for m in ("v05", "v06", "v07")},
        seconds={m: sum(r["seconds"] for r in v["runs"]) for m, v in data.items()},
        fits=sum(a["fits"] for a, _ in pairs),
        cap=sum(b["fits"] for _, b in pairs),
        agree=sum(a["key"] == b["key"] for a, b in pairs),
        regret=float(np.mean(gaps)),
        positive=float(np.mean(np.maximum(0, gaps))),
    )


def main() -> None:
    """Save one auditable record per task, separating supplementary data."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    results = {
        suite: {n: stats(root, n) for n in names}
        for suite, names in (
            ("Real", REAL),
            ("Synthetic", STRESS),
            ("Supplementary", EXTRA),
        )
    }
    (root.parent / "intervals.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
