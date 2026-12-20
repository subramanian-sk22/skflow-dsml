"""Offline paired suite. Run python benchmark_suite.py --help for usage."""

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
import pandas as pd
from scipy.stats import t
from sklearn import datasets
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NAMES = [
    "Numeric",
    "Tickets",
    "Iris",
    "Wine",
    "Diabetes",
    "Digits",
    "Moons",
    "Circles",
    "Blobs",
    "Imbalanced",
    "Noisy",
    "Sparse signal",
    "Missing numeric",
    "Mixed",
    "Text only",
    "Linear",
    "Friedman 1",
    "Friedman 2",
    "Friedman 3",
    "Missing regression",
]
MODES = ["v05", "v06", "tuned", "full"]


def dataset(name: str) -> tuple[pd.DataFrame, bool]:
    """Return a fixed data generating process per name. Seeds vary splits only."""
    rng = np.random.default_rng(42)
    cls = name != "Diabetes" and name not in NAMES[15:]
    if name in ("Tickets", "Text only"):
        from demo import tickets

        f = tickets().rename(columns={"resolved": "target"})
        return f[["note", "target"]] if name == "Text only" else f.drop(
            columns=["when", "region"]
        ), True
    real = {
        "Iris": datasets.load_iris,
        "Wine": datasets.load_wine,
        "Diabetes": datasets.load_diabetes,
        "Digits": datasets.load_digits,
    }
    if name in real:
        x, y = real[name](return_X_y=True)
        if name == "Digits":
            x, y = x[:400], y[:400]
    elif name == "Numeric":
        x, y = datasets.make_classification(
            n_samples=2400, n_features=16, n_informative=8, random_state=42
        )
    elif name in ("Moons", "Circles"):
        make = datasets.make_moons if name == "Moons" else datasets.make_circles
        x, y = make(220, noise=0.12, random_state=42)
    elif name == "Blobs":
        x, y = datasets.make_blobs(
            220, centers=4, n_features=6, cluster_std=3.0, random_state=42
        )
    elif name.startswith("Friedman"):
        x, y = getattr(datasets, "make_friedman" + name[-1])(
            n_samples=220, noise=0.5, random_state=42
        )
    elif cls:
        x, y = datasets.make_classification(
            n_samples=240,
            n_features=40 if name == "Sparse signal" else 10,
            n_informative=3 if name == "Sparse signal" else 6,
            flip_y=0.24 if name == "Noisy" else 0.01,
            weights=[0.88, 0.12] if name == "Imbalanced" else None,
            random_state=42,
        )
    else:
        x, y = datasets.make_regression(
            n_samples=240, n_features=10, n_informative=6, noise=15, random_state=42
        )
    if name.startswith("Missing"):
        x[rng.random(x.shape) < 0.15] = np.nan
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    if name == "Mixed":
        df["x0"] = pd.cut(df.x0, 4, labels=list("abcd")).astype(str)
    return df.assign(target=y), cls


def standalone(
    x: pd.DataFrame, y: pd.Series, folds: list, cls: bool, seed: int
) -> GridSearchCV:
    """Tune two linear settings and two forest depths within the outer training set."""
    branches = []
    nums = x.select_dtypes(include="number").columns.tolist()
    if nums:
        branches.append(("num", make_pipeline(SimpleImputer(), StandardScaler()), nums))
    if "note" in x:
        branches.append(("text", TfidfVectorizer(max_features=2048), "note"))
    cats = [c for c in x if c not in nums and c != "note"]
    if cats:
        branches.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    linear = (
        LogisticRegression(
            class_weight="balanced",
            solver="newton-cg",
            max_iter=1500,
            random_state=seed,
        )
        if cls
        else Ridge(solver="lsqr")
    )
    forest = (RandomForestClassifier if cls else RandomForestRegressor)(
        random_state=seed, n_estimators=40, n_jobs=1
    )
    grid = [
        {"model": [linear], "model__C" if cls else "model__alpha": [0.1, 1.0]},
        {"model": [forest], "model__max_depth": [6, None]},
    ]
    pipe = Pipeline([("pre", ColumnTransformer(branches)), ("model", linear)])
    return GridSearchCV(
        pipe,
        grid,
        cv=folds,
        scoring="balanced_accuracy" if cls else "neg_mean_absolute_error",
        error_score="raise",
    ).fit(x, y)


def worker(name: str, mode: str, base: Path) -> dict[str, Any]:
    """One fresh process per dataset and method. Use paired two-fold outer CV."""
    import resource

    if mode == "v05":
        sys.path.insert(0, str(base.resolve()))
    import skflow_dsml as sk
    import skflow_dsml.study as core

    if mode in ("v06", "full") and sk.__version__ != "0.6.0":
        raise ValueError("Legacy suite requires 0.6.0. Use python -m benchmarks.run.")
    if mode == "v05" and sk.__version__ != "0.5.0a1":
        raise ValueError("Specify a trusted 0.5.0a1 source root with --base.")
    df, cls = dataset(name)
    y = df.target
    x = df.drop(columns="target")
    split = StratifiedKFold if cls else KFold
    output = []
    for seed in range(42, 47):
        for i, (tr, te) in enumerate(
            split(2, shuffle=True, random_state=seed).split(x, y)
        ):
            inner = list(
                split(3, shuffle=True, random_state=seed).split(x.iloc[tr], y.iloc[tr])
            )
            t0 = perf_counter()
            if mode == "tuned":
                grid = standalone(x.iloc[tr], y.iloc[tr], inner, cls, seed)
                pred = grid.predict(x.iloc[te])
                result = (balanced_accuracy_score if cls else mean_absolute_error)(
                    y.iloc[te], pred
                )
                key = str(grid.best_params_)
                fits = 12
            else:
                settings = (
                    {}
                    if mode == "v05"
                    else {
                        **sk.quickstart.PRESETS["balanced"],
                        "policy": "exhaustive" if mode == "full" else "confidence",
                    }
                )
                with patch.object(core, "partition", return_value=(tr, te, inner)):
                    model = sk.Dataset(df).train(
                        "target",
                        "classification" if cls else "regression",
                        seed=seed,
                        text="note" if "note" in x else None,
                        **settings,
                    )
                result, key = model.score, model.selection
                fits = model.run_info["budget"]["cv_fits_used"]
            output.append(
                dict(
                    seed=seed,
                    fold=i,
                    score=result,
                    key=key,
                    fits=fits,
                    seconds=perf_counter() - t0,
                )
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        mode=mode,
        cls=cls,
        runs=output,
        peak=rss / (2**20 if sys.platform == "darwin" else 1024),
    )


def run_pair(item: tuple[str, str, Path, Path]) -> str:
    """Collect a worker's results, preserving its failure if it exits early."""
    name, mode, base, out = item
    args = [sys.executable, __file__, "--base", str(base), "--worker", name, mode]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    path = out / f"{NAMES.index(name):02d}-{mode}.json"
    result = subprocess.run(args, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"Failed {name} {mode}. No summary generated.\n{result.stderr[-1800:]}"
        )
    data = json.loads(result.stdout)
    path.write_text(json.dumps(data), encoding="utf-8")
    return f"{name} {mode} complete"


def collect(out: Path) -> dict[str, dict[str, Any]]:
    """Read one result per engine, keyed by dataset."""
    return {
        n: {m: json.loads((out / f"{i:02d}-{m}.json").read_text()) for m in MODES}
        for i, n in enumerate(NAMES)
    }


def summarize(out: Path, repeat: Path | None) -> None:
    """Aggregate by seed and use a paired t interval on the five mean differences."""
    records = collect(out)
    other = collect(repeat) if repeat else None
    overview = []
    details = []
    agree = used = allowed = matched = 0
    critical = t.ppf(0.975, 4) / np.sqrt(5)
    for name, data in records.items():
        scale = 100 if data["v06"]["cls"] else 1
        unit = "BA %" if scale == 100 else "MAE"
        values = {}
        for mode in MODES:
            runs = data[mode]["runs"]
            scores = (
                np.array([r["score"] for r in runs]).reshape(5, 2).mean(axis=1) * scale
            )
            values[mode] = scores
            avg, sd = scores.mean(), scores.std(ddof=1)
            elapsed = np.mean([r["seconds"] for r in runs])
            details.append(
                f"| {name} | {mode} | {avg:.3f} | {sd:.3f} | "
                f"{avg - critical * sd:.3f} to {avg + critical * sd:.3f} | "
                f"{elapsed:.3f} | "
                f"{data[mode]['peak']:.1f} |"
            )
            if other:
                for r, s in zip(runs, other[name][mode]["runs"], strict=True):
                    matched += int(
                        all(
                            r[k] == s[k]
                            for k in ("seed", "fold", "score", "key", "fits")
                        )
                    )
        for a, b in zip(data["v06"]["runs"], data["full"]["runs"], strict=True):
            agree += a["key"] == b["key"]
            used += a["fits"]
            allowed += b["fits"]
        row = f"| {name} | {unit} | " + " | ".join(
            f"{values[m].mean():.2f}" for m in MODES[:3]
        )
        for m in ["v05", "tuned"]:
            diff = (values["v06"] - values[m]) * (1 if scale == 100 else -1)
            mean, hw = diff.mean(), critical * diff.std(ddof=1)
            status = (
                "no significant change"
                if abs(mean) <= hw + 1e-10
                else ("gain" if mean > 0 else "loss")
            )
            row += f" | {mean:+.2f} ± {hw:.2f} ({status})"
        overview.append(row + " |")
    lines = [
        "# Paired CPU benchmark",
        "",
        "Five shuffled two-fold repetitions (seeds 42–46), three inner folds. "
        "The training and scoring calls use identical row indices for every method. "
        "BA is balanced accuracy in percent. MAE is mean absolute error. "
        "Positive paired changes favor v0.6. Intervals use five seed means and "
        "Student's t with four degrees of freedom. Overlapping data across repetitions "
        "makes the intervals approximate. No multiple-testing correction.",
        "",
        "v05 uses original defaults. v06 uses balanced. full evaluates the same "
        "candidate cap exhaustively. tuned uses two linear settings and two forest "
        "depths in scikit-learn. Timings include selection, refit and evaluation. "
        "Peak RSS includes Python and imports per method and dataset. "
        "Parallel workers compete for CPU. Use the standalone benchmark for latency.",
        "",
        "Iris, Wine, Diabetes and the first 400 Digits rows ship with scikit-learn. "
        "The other 16 are offline generated tasks, some related. Tickets and Text only "
        "use shuffled splits here. Use the demo for forward validation.",
        "",
        f"Agreement {agree}/200. CV fits {used}/{allowed}. "
        f"Savings {100 * (1 - used / allowed):.2f}%.",
        f"Identical repeated results {matched}/800." if other else "Repeat pending.",
        "",
        "| Data | Unit | v05 | v06 | tuned | Change vs v05 | Change vs tuned |",
        "|---|---|---:|---:|---:|---|---|",
        *overview,
        "",
        "## Full measurements",
        "",
        "| Dataset | Method | Mean | SD | 95% interval | Mean seconds | Peak MiB |",
        "|---|---|---:|---:|---|---:|---:|",
        *details,
    ]
    (out / "BENCHMARK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))


def main() -> None:
    """Example: python benchmark_suite.py --base /tmp/v05 --out /tmp/first."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--repeat", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--worker", nargs=2)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker, args.base), allow_nan=False))
        return
    if not args.out:
        p.error("Provide --out DIRECTORY")
    if not args.summarize:
        args.out.mkdir(exist_ok=True, parents=True)
        jobs = [(n, m, args.base, args.out) for n in NAMES for m in MODES]
        with ThreadPoolExecutor(args.workers) as pool:
            for message in pool.map(run_pair, jobs):
                print(message, flush=True)
    summarize(args.out, args.repeat)


if __name__ == "__main__":
    main()
