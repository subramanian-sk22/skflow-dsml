"""Paired, offline release comparison. Execute as python -m benchmarks.run."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.stats import t
from sklearn.model_selection import KFold, StratifiedKFold

from benchmark_suite import dataset
from benchmarks.fetch_data import CLASS, NAMES, cached

REAL = ["Iris", "Wine", "Diabetes", "Digits", *NAMES]
STRESS = [
    "Numeric",
    "Tickets",
    "Imbalanced",
    "Noisy",
    "Sparse signal",
    "Missing numeric",
    "Mixed",
    "Missing regression",
]
ALL = REAL + STRESS
MODES = ["v05", "v06", "v07", "full", "thorough", "words", "chars"]
Row = dict[str, Any]


def evaluate(name: str, mode: str, source: Path) -> Row:
    """Run five two-fold repetitions with identical inner and outer splits."""
    import resource

    sys.path.insert(0, str(source.resolve()))
    import skflow_dsml as sk
    import skflow_dsml.study as core

    if (
        mode in ("v05", "v06")
        and sk.__version__ != {"v05": "0.5.0a1", "v06": "0.6.0"}[mode]
    ):
        raise ValueError(f"Incorrect source for {mode} at {source}")
    df, cls = (cached(name), name in CLASS) if name in NAMES else dataset(name)
    y = df.target
    splitter = StratifiedKFold if cls else KFold
    runs = []
    for seed in range(42, 47):
        for i, (tr, te) in enumerate(
            splitter(2, shuffle=True, random_state=seed).split(df, y)
        ):
            folds = list(
                splitter(3, shuffle=True, random_state=seed).split(tr, y.iloc[tr])
            )
            options: Row = (
                {}
                if mode == "v05"
                else dict(
                    sk.quickstart.PRESETS[
                        "thorough" if mode == "thorough" else "balanced"
                    ]
                )
            )
            if mode == "adaptive":
                options["policy"] = "adaptive"
            if mode == "full":
                options["policy"] = "exhaustive"
            if mode in ("words", "chars"):
                options["text_mode"] = mode
            with patch.object(core, "partition", return_value=(tr, te, folds)):
                start = perf_counter()
                model = sk.Dataset(df).train(
                    "target",
                    "classification" if cls else "regression",
                    seed=seed,
                    text="note" if "note" in df else None,
                    **options,
                )
                elapsed = perf_counter() - start
            b = model.run_info["budget"]
            runs.append(
                dict(
                    seed=seed,
                    fold=i,
                    score=model.score,
                    key=model.selection,
                    fits=b["cv_fits_used"],
                    allowed=b["cv_fits_allowed"],
                    seconds=elapsed,
                    stress=model.run_info.get("stress_tests", {}),
                )
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        mode=mode,
        version=sk.__version__,
        cls=cls,
        rows=len(df),
        peak=rss / (2**20 if sys.platform == "darwin" else 1024),
        runs=runs,
    )


def path(out: Path, name: str, mode: str) -> Path:
    """Name one atomic dataset/method result."""
    return out / f"{name.replace(' ', '_')}-{mode}.json"


def launch(job: tuple[Path, str, str, Path]) -> None:
    out, name, mode, src = job
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.run", "--worker", name, mode, str(src)],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(f"{name} {mode} failed\n{result.stderr[-2000:]}")
    data = json.loads(result.stdout)
    file = path(out, name, mode)
    file.with_suffix(".tmp").write_text(json.dumps(data, allow_nan=False))
    file.with_suffix(".tmp").replace(file)
    print(name, mode, "OK", flush=True)


def samples(data: Row) -> np.ndarray:
    """Pair observations by both seed and fold before averaging."""
    runs = data["runs"]
    if [(r["seed"], r["fold"]) for r in runs] != [
        (s, f) for s in range(42, 47) for f in range(2)
    ]:
        raise ValueError("Missing or reordered folds")
    return np.array([r["score"] for r in runs]).reshape(5, 2).mean(axis=1) * (
        100 if data["cls"] else 1
    )


def delta(a: np.ndarray, b: np.ndarray, cls: bool) -> tuple[str, str]:
    """Paired Student interval on seed means. Positive favors the new release."""
    d = (a - b) * (1 if cls else -1)
    hw = float(t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5))
    mean = float(d.mean())
    if not np.isfinite(mean + hw):
        raise ValueError("Non-finite measurements")
    verdict = "tie" if abs(mean) <= hw + 1e-12 else ("win" if mean > 0 else "loss")
    return f"{mean:+.3f} ± {hw:.3f} {verdict}", verdict


def comparable(data: Row) -> list[Row]:
    """Exclude timing and memory noise, retain every prediction metric."""
    return [{k: v for k, v in r.items() if k != "seconds"} for r in data["runs"]]


def summarize(
    out: Path, names: list[str], modes: list[str], repeat: Path | None, gate: str | None
) -> int:
    """Generate the paired report. Return nonzero on regression or drift."""
    lines = [
        "# Paired CPU results",
        "",
        "Five seeds (42–46), two outer folds, three inner folds. BA is "
        "balanced accuracy in percent. MAE is in target units. Positive "
        "changes favor the last release. Paired 95% t intervals use five "
        "seed means. Overlapping splits make them approximate. No "
        "multiplicity correction. Ties include zero. ",
        "",
    ]
    details = [
        "## Resource and score details",
        "",
        "|Data|Method|Mean|SD|95% CI|Mean s|Peak RSS MiB|Fits|Allowed|",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    scores = [m for m in ("v05", "v06", "v07") if m in modes]
    if "adaptive" in modes:
        if "v07" in modes or gate:
            raise ValueError("Run adaptive separately from historical v07 gates")
        scores = [m for m in ("full", "adaptive") if m in modes]
    candidate = "adaptive" if "adaptive" in modes else "v07"
    total = equal = agree = pairs = 0
    stress = []
    text = []
    failed = []
    totals = {m: [0.0, 0.0, 0.0] for m in modes}
    for section, group in [("Real", REAL), ("Synthetic", STRESS)]:
        selected = [n for n in group if n in names]
        if not selected:
            continue
        counts = {m: dict(win=0, tie=0, loss=0) for m in scores[:-1]}
        header = ["Data", "Rows", "Unit", *scores, *["vs " + m for m in scores[:-1]]]
        lines.extend(
            [
                "## " + section,
                "",
                "|" + "|".join(header) + "|",
                "|" + "---|" * len(header),
            ]
        )
        for name in selected:
            data = {}
            values = {}
            for m in modes:
                if m in ("words", "chars") and name not in ("Reviews", "Tickets"):
                    continue
                d = json.loads(path(out, name, m).read_text())
                if (d["name"], d["mode"]) != (name, m):
                    raise ValueError("Incorrect dataset or mode")
                data[m] = d
                a = values[m] = samples(d)
                avg = a.mean()
                sd = a.std(ddof=1)
                half = t.ppf(0.975, 4) * sd / np.sqrt(5)
                used, cap, elapsed = [
                    sum(r[k] for r in d["runs"]) for k in ("fits", "allowed", "seconds")
                ]
                totals[m] = [u + v for u, v in zip(totals[m], [used, cap, elapsed])]
                details.append(
                    f"|{name}|{m}|{avg:.4f}|{sd:.4f}|"
                    f"{avg - half:.4f} to {avg + half:.4f}|"
                    f"{elapsed / 10:.4f}|{d['peak']:.1f}|{used}|{cap}|"
                )
                if repeat:
                    other = json.loads(path(repeat, name, m).read_text())
                    total += 10
                    equal += sum(
                        x == y
                        for x, y in zip(comparable(d), comparable(other), strict=True)
                    )
            if "full" in data and candidate in data:
                pairs += 10
                agree += sum(
                    x["key"] == y["key"]
                    for x, y in zip(
                        data[candidate]["runs"], data["full"]["runs"], strict=True
                    )
                )
            row = [
                name,
                str(d["rows"]),
                "BA %" if d["cls"] else "MAE",
                *[f"{values[m].mean():.3f}" for m in scores],
            ]
            for m in counts:
                diff, v = delta(values[scores[-1]], values[m], d["cls"])
                row.append(diff)
                counts[m][v] += 1
                if v == "loss" and gate in (m, "all"):
                    failed.append(name + " vs " + m)
            lines.append("|" + "|".join(row) + "|")
            if "v07" in data and data["v07"]["runs"][0].get("stress"):
                items = data["v07"]["runs"]
                unit = "points" if d["cls"] else "MAE"
                factor = 100 if d["cls"] else 1
                damage = [
                    factor * np.mean([r["stress"][k]["drop"] for r in items])
                    for k in ("10%", "20%", "30%", "column")
                ]
                field = items[0]["stress"]["column"]["field"]
                stress.append(
                    "|"
                    + "|".join([name, unit, *[f"{n:.3f}" for n in damage], field])
                    + "|"
                )
                if "words" in data and "chars" in data:
                    text.append(
                        "|"
                        + name
                        + "|"
                        + "|".join(
                            f"{values[k].mean():.3f}" for k in ("words", "chars", "v07")
                        )
                        + "|"
                    )
        lines.append("")
        lines.extend(
            f"Against {m}, {counts[m]['win']} wins, "
            f"{counts[m]['tie']} ties, {counts[m]['loss']} losses."
            for m in counts
        )
        lines.append("")
    for m, (used, cap, elapsed) in totals.items():
        if cap:
            lines.append(
                f"- {m} used {used:.0f}/{cap:.0f} fits, "
                f"saved {100 * (1 - used / cap):.2f}%, {elapsed:.3f} aggregate seconds."
            )
    if pairs:
        lines.append(
            f"- Exhaustive agreement {agree}/{pairs} ({100 * agree / pairs:.2f}%)."
        )
    if repeat:
        lines.append(f"- Exact matches {equal}/{total}.")
    if gate:
        lines.append("- Gate failures " + (", ".join(failed) or "none"))
    if totals.get("v05", [0, 0, 0])[2] and "v07" in totals:
        ratio = totals["v07"][2] / totals["v05"][2]
        lines.append(f"- Balanced to v0.5 aggregate time ratio {ratio:.3f}×.")
    if stress:
        lines += [
            "",
            "## Reserved holdout stress",
            "",
            "Mean drop across ten folds. Negative means improvement.",
            "The outage removes the first input for every held-out row.",
            "",
            "|Dataset|Unit|10%|20%|30%|Outage|Column|",
            "|---|---|---:|---:|---:|---:|---|",
            *stress,
        ]
    if text:
        lines += [
            "",
            "## Text options",
            "",
            "Balanced accuracy in percent.",
            "",
            "|Dataset|Word|Character|Both|",
            "|---|---:|---:|---:|",
            *text,
        ]
    (out / "REPORT.md").write_text("\n".join(lines + ["", *details]) + "\n")
    print("\n".join(lines))
    return 2 if failed or equal != total else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v05", type=Path, default=Path("/tmp/skflow6/base"))
    p.add_argument("--v06", type=Path, default=Path("/tmp/sk7"))
    p.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    p.add_argument(
        "--modes", nargs="+", choices=[*MODES, "adaptive"], default=["adaptive", "full"]
    )
    p.add_argument("--data", nargs="+", choices=ALL, default=REAL)
    p.add_argument("--worker", nargs=3)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--gate", choices=["v05", "v06", "all"])
    p.add_argument("--repeat", type=Path)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.worker:
        name, mode, source = args.worker
        print(json.dumps(evaluate(name, mode, Path(source)), allow_nan=False))
        return 0
    if args.gate and (
        "v07" not in args.modes
        or not set(["v05", "v06"] if args.gate == "all" else [args.gate]).issubset(
            args.modes
        )
    ):
        p.error("Gate requires both the baseline and v07.")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        jobs = [
            (args.out, n, m, {"v05": args.v05, "v06": args.v06}.get(m, Path.cwd()))
            for n in args.data
            for m in args.modes
            if m not in ("words", "chars") or n in ("Tickets", "Reviews")
        ]
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(launch, jobs))
    return summarize(args.out, args.data, args.modes, args.repeat, args.gate)


if __name__ == "__main__":
    raise SystemExit(main())
