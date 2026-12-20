"""Run the frozen benchmark with one isolated interpreter per version and policy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from benchmarks import additional, run

VERSIONS = {
    "v05": "0.5.0a1",
    "v06": "0.6.0",
    "v07": "0.7.0",
    "v08": "0.8.0",
    "full": "0.8.0",
}


def collect(out: Path, mode: str, source: Path) -> None:
    """Resume complete and validated dataset blocks without rerunning earlier seeds."""
    for name in [*run.ALL, *additional.EXTRA]:
        dst = run.path(out, name, mode)
        if dst.exists():
            row = json.loads(dst.read_text())
        else:
            if name in additional.EXTRA:
                with patch.object(run, "dataset", additional.load):
                    row = run.evaluate(name, mode, source)
            else:
                row = run.evaluate(name, mode, source)
        if (row["name"], row["mode"], row["version"]) != (name, mode, VERSIONS[mode]):
            raise ValueError(f"Unexpected version or dataset for {dst}")
        run.samples(row)
        if not dst.exists():
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)


def main() -> None:
    """Keep comparison functions, outer split order and presets in benchmarks.run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sources", nargs=3, metavar=("V05", "V06", "V07"))
    parser.add_argument("--worker", nargs=2, metavar=("MODE", "ROOT"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        collect(args.out, args.worker[0], Path(args.worker[1]))
        return
    if not args.sources:
        parser.error("Supply the three original release roots with --sources")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTHONHASHSEED="0",
    )

    def launch(job: tuple[str, str]) -> None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.confirm",
                str(args.out),
                "--worker",
                *job,
            ],
            env=env,
            check=True,
        )

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(launch, zip(VERSIONS, [*args.sources, ".", "."], strict=True)))


if __name__ == "__main__":
    main()
