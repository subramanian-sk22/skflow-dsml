"""Measure balanced against the prior source and the same exhaustive candidate set."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmarks.run import ALL, evaluate, path

ROOT = Path("benchmarks/results/v09")


def collect(job: tuple[str, Path, int]) -> None:
    """Each process imports exactly one version for its assigned datasets."""
    mode, src, offset = job
    for name in ALL[offset::2]:
        dest = path(ROOT, name, mode)
        if dest.exists():
            continue
        row = evaluate(name, mode, src)
        if row["version"] != ("0.8.0" if mode == "v08" else "0.9.0"):
            raise ValueError("Incorrect release source")
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(row, allow_nan=False))
        temp.replace(dest)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for offset in (0, 1):
        with ProcessPoolExecutor(3) as pool:
            list(
                pool.map(
                    collect,
                    [
                        (m, Path(sys.argv[1]) if m == "v08" else Path.cwd(), offset)
                        for m in ("v08", "v09", "full")
                    ],
                )
            )
