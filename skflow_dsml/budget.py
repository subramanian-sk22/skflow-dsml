"""Isolated fit worker for bounded studies. Never accepts an external model file."""

from __future__ import annotations

import concurrent.futures
import os
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd


def subset(
    idx: np.ndarray, y: pd.Series, cls: bool, frac: float, seed: int
) -> np.ndarray:
    """Nested seeded subsamples of one training fold. O(n log n) time, O(n) space."""
    rng = np.random.default_rng(seed)
    if cls:
        parts = pd.factorize(y.iloc[idx])[0]
        groups = pd.Series(idx).groupby(parts, sort=False)
        return np.sort(
            np.concatenate(
                [rng.permutation(g)[: max(2, round(len(g) * frac))] for _, g in groups]
            )
        )
    return np.sort(rng.permutation(idx)[: max(3, round(len(idx) * frac))])


def peak_mb() -> float:
    """Read process peak RSS in MiB if available."""
    if sys.platform == "win32":
        return 0.0
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def watch(stop: threading.Event, limit: float) -> None:
    """Check only this disposable child process and stop it on RSS overflow."""
    while not stop.wait(0.025):
        if peak_mb() > limit:
            os._exit(74)


def serve(reader: BinaryIO, writer: BinaryIO) -> None:
    """Fit only requests received over the private parent pipe."""
    from .study import Study

    study = Study.__new__(Study)
    while True:
        try:
            state, key, fold = pickle.load(reader)
        except EOFError:
            return
        ceiling = state.pop("worker_ceiling", None)
        if ceiling and sys.platform == "linux":
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            size = int(ceiling * 2**20)
            if soft == resource.RLIM_INFINITY or size < soft:
                resource.setrlimit(resource.RLIMIT_AS, (size, hard))
        stop = threading.Event()
        if ceiling and sys.platform == "darwin":
            if peak_mb() > ceiling:
                pickle.dump(MemoryError("Worker already exceeds RSS ceiling"), writer)
                writer.flush()
                continue
            threading.Thread(target=watch, args=(stop, ceiling), daemon=True).start()
        study.__dict__.update(state)
        study._cached = lru_cache(maxsize=1)(study._transform)
        try:
            start = time.perf_counter()
            rss = peak_mb()
            value = study.fit_candidate(key, fold)
            if ceiling and peak_mb() > ceiling:
                raise MemoryError("Worker peak exceeded ceiling")
            value = (value, time.perf_counter() - start, peak_mb() - rss)
        except (ValueError, MemoryError) as exc:
            value = exc
        stop.set()
        study._cached.cache_clear()
        pickle.dump(value, writer, protocol=5)
        writer.flush()


class Worker:
    """Serialize fits per bounded study and interrupt overdue work."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys;from skflow_dsml.budget import serve;"
                "serve(sys.stdin.buffer,sys.stdout.buffer)",
            ],
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.pool = ThreadPoolExecutor(max_workers=1)

    def close(self) -> None:
        """Reap the child and its pipes even when it is still fitting."""
        self.proc.kill()
        self.proc.wait()
        self.pool.shutdown()
        for pipe in [self.proc.stdin, self.proc.stdout]:
            if pipe:
                with suppress(BrokenPipeError):
                    pipe.close()

    def run(self, study: Any, key: str, fold: int) -> Any:
        """Bound communication and computation by the remaining wall time."""
        state = {
            k: getattr(study, k)
            for k in (
                "a",
                "u",
                "cls",
                "features",
                "seed",
                "folds",
                "groups",
                "trials",
                "imbalanced",
                "forest_trees",
                "n_jobs",
                "members",
                "fraction",
                "train_mask",
                "controls",
                "robust_scale",
                "log_target",
            )
        }
        state.update(
            worker=None,
            fit_count=0,
            deadline=None,
            ceiling=None,
            worker_ceiling=study.ceiling,
        )

        def request() -> Any:
            assert self.proc.stdin and self.proc.stdout
            pickle.dump((state, key, fold), self.proc.stdin, protocol=5)
            self.proc.stdin.flush()
            return pickle.load(self.proc.stdout)

        remaining = (
            None if study.deadline is None else study.deadline - time.perf_counter()
        )
        try:
            result = self.pool.submit(request).result(timeout=remaining)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError("Worker deadline exceeded") from exc
        except (BrokenPipeError, EOFError) as exc:
            raise MemoryError("Fit worker exited") from exc
        if isinstance(result, Exception):
            raise result
        value, study.elapsed_worker, study.worker_rss = result
        return value
