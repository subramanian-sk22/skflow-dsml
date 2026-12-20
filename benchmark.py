"""Small matched-holdout CPU benchmark in independent POSIX workers."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from importlib.metadata import distribution
from pathlib import Path
from typing import Any


def installed(names: list[str]) -> int:
    """Sum installed files excluding bytecode. O(f) time and space."""
    paths: set[Path] = set()
    for name in names:
        dist = distribution(name)
        for item in dist.files or ():
            if item.suffix != ".pyc":
                paths.add(Path(dist.locate_file(item)))
    return sum(p.stat().st_size for p in paths if p.is_file())


def worker(mode: str) -> None:
    """Collect split, training and evaluation time plus process peak RSS."""
    import resource

    import numpy as np
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if mode == "skflow":
        from skflow_dsml import AutoML
    x, y = make_classification(
        n_samples=2400, n_features=16, n_informative=8, random_state=42
    )
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    start = time.perf_counter()
    if mode == "skflow":
        model = AutoML(seed=42, max_candidates=2).fit(frame, y)
        score = model.model.score
        fits = model.model.run_info["budget"]["cv_fits_used"] + 1
    else:
        train, test = train_test_split(
            np.arange(len(y)), test_size=0.2, stratify=y, random_state=42
        )
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                solver="newton-cg",
                class_weight="balanced",
                random_state=42,
                max_iter=1500,
            ),
        )
        pipeline.fit(frame.iloc[train], y[train])
        score = balanced_accuracy_score(y[test], pipeline.predict(frame.iloc[test]))
        fits = 1
    elapsed = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            [elapsed, rss / (2**20 if sys.platform == "darwin" else 1024), score, fits]
        )
    )


def main() -> None:
    """Median of three independent samples per method. O(r) samples and storage."""
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    packages = ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"]
    shared = packages + ["pandas", "pytz", "tzdata", "python-dateutil", "six"]
    print("# CPU benchmark\n")
    print(
        "2,400 rows × 16 features · seed 42 · same stratified 80/20 split · "
        "median of 3 fresh processes.\n"
    )
    print(
        "| Workflow | Seconds | Peak RSS MiB | Installed MiB | "
        "Balanced accuracy | Fits |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for mode in ("sklearn", "skflow"):
        samples = [
            json.loads(
                subprocess.check_output([sys.executable, __file__, mode], env=env)
            )
            for _ in range(3)
        ]
        elapsed, rss, score, fits = map(statistics.median, zip(*samples))
        size = installed(shared + ([] if mode == "sklearn" else ["skflow-dsml"]))
        print(
            f"| {mode} | {elapsed:.4f} | {rss:.2f} | {size / 2**20:.3f} "
            f"| {score:.5f} | {fits} |"
        )
    print(
        f"\nSKFlow alone {installed(['skflow-dsml']) / 1024:.1f} KiB. "
        f"scikit-learn stack without pandas {installed(packages) / 2**20:.3f} MiB."
    )
    print(
        "\nTime excludes imports and data generation. Peak RSS includes both. "
        "Install size excludes bytecode. Both use pandas. "
        "Baseline fits one logistic pipeline. "
        "SKFlow runs search, masking, evaluation and refit."
    )


def profile_release(source: str | None = None) -> None:
    """Time one revision, then profile separately on the specified numeric fixture."""
    import contextlib
    import cProfile
    import io
    import pstats

    import pandas as pd
    from sklearn.datasets import make_classification

    if source:
        sys.path.insert(0, str(Path(source).resolve()))
    import skflow_dsml as sk

    x, y = make_classification(
        n_samples=2400, n_features=16, n_informative=8, random_state=42
    )
    d = pd.DataFrame(x, columns=[f"x{i}" for i in range(16)]).assign(target=y)

    def fit() -> Any:
        """Use the same two-family plan and deterministic holdout."""
        with contextlib.redirect_stdout(io.StringIO()):
            return sk.Dataset(d).train(
                "target", "classification", seed=42, stable=True, max_candidates=2
            )

    times = []
    for _ in range(5):
        start = time.perf_counter()
        fitted = fit()
        times.append(time.perf_counter() - start)
    print("Source", sk.__file__, "median seconds", statistics.median(times), times)
    print(fitted.selection, fitted.diagnose())
    profiler = cProfile.Profile()
    profiler.runcall(fit)
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(15)
    if source is None:
        s = time.perf_counter()
        balanced = sk.train(d, "target")
        print(
            "Balanced seconds",
            time.perf_counter() - s,
            balanced.selection,
            balanced.diagnose(),
        )
        from demo import tickets

        f = tickets()
        for upgrade in [False, True]:
            text = sk.train(
                f,
                "resolved",
                text="note",
                time_col="when",
                audit="region",
                ram_mb=256,
                gap=2,
                ngrams=upgrade,
            )
            print(
                "Ngrams",
                upgrade,
                text.selection,
                text.diagnose(),
                text.run_info["budget"],
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--profile"]:
        profile_release(sys.argv[2] if len(sys.argv) > 2 else None)
    elif len(sys.argv) > 1:
        worker(sys.argv[1])
    else:
        main()
