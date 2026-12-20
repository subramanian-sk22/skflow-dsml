"""Development-only diagnostics on two seeds. Never reads release results."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import KFold, StratifiedKFold

from benchmarks.run import ALL, CLASS, NAMES, cached, dataset

DEV = (101, 103)
CLEAN = ("Diabetes", "Gapminder", "Sparse signal", "CPU", "Zoo", "Election")
Row = dict[str, Any]


def ranks(
    pilot: list[Row], full: dict[str, float], sign: int
) -> tuple[list[Row], float | None]:
    """Pair ranks within the surviving cohort and log every eliminated entry."""
    valid = [e for e in pilot if e.get("cv") is not None and e["pipeline"] in full]
    a = rankdata([-sign * e["cv"] for e in valid])
    b = rankdata([-sign * full[e["pipeline"]] for e in valid])
    eliminated = [
        dict(key=e["pipeline"], stage=e["fraction"], pilot=float(i), full=float(j))
        for e, i, j in zip(valid, a, b)
        if e["status"] != "promoted"
    ]
    eliminated.extend(
        dict(key=e["pipeline"], stage=e["fraction"], pilot=None, full=None)
        for e in pilot
        if e not in valid and e["status"] != "promoted"
    )
    rho = (
        float(np.corrcoef(a, b)[0, 1])
        if len(a) > 1 and np.ptp(a) * np.ptp(b) > 0
        else None
    )
    return eliminated, rho


def evaluate(item: tuple[str, str, str]) -> Row:
    """Keep outer data fixed while perturbing only the inner split seed."""
    name, mode, source = item
    sys.path.insert(0, source)
    import skflow_dsml as sk
    import skflow_dsml.study as core

    frame, cls = (cached(name), name in CLASS) if name in NAMES else dataset(name)
    split = StratifiedKFold if cls else KFold
    task = "classification" if cls else "regression"
    sign = 1 if cls else -1
    rows = []
    for seed in DEV:
        for i, (tr, te) in enumerate(
            split(2, shuffle=True, random_state=seed).split(frame, frame.target)
        ):

            def run(policy: str = "confidence", offset: int = 0, **extra: Any) -> Any:
                inner = list(
                    split(3, shuffle=True, random_state=seed + offset).split(
                        tr, frame.target.iloc[tr]
                    )
                )
                opts = (
                    {}
                    if mode == "v05"
                    else dict(sk.quickstart.PRESETS["balanced"], policy=policy)
                )
                opts.update(extra)
                if (
                    mode in ("greedy", "log", "scaling", "words", "chars")
                    and "log_target" in inspect.signature(sk.Study).parameters
                ):
                    opts.update(log_target=False, robust_scale=False)
                if "note" in frame:
                    opts["text"] = "note"
                with patch.object(core, "partition", return_value=(tr, te, inner)):
                    st = sk.Study(frame, "target", task, seed=seed, **opts)
                    if mode in ("greedy", "log", "scaling"):
                        from benchmarks.trials import trial

                        return trial(st, mode, core)
                    if mode == "rare":
                        from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

                        import skflow_dsml.features as features

                        def plain(factory: Any) -> Any:
                            def make(**kwargs: Any) -> Any:
                                kwargs.pop("min_frequency", None)
                                return factory(**kwargs)

                            return make

                        with (
                            patch.object(
                                features, "OneHotEncoder", plain(OneHotEncoder)
                            ),
                            patch.object(
                                features, "OrdinalEncoder", plain(OrdinalEncoder)
                            ),
                        ):
                            return st.run()
                    return st.run()

            start = perf_counter()
            opt = {
                "words": {"text_mode": "words"},
                "chars": {"text_mode": "chars"},
                "mask": {"train_mask": 0},
                "one_se": {"one_se": False},
                "indicators": {"indicators": False},
                "no_log": {"log_target": False},
                "no_scale": {"robust_scale": False},
                "parallel": {"n_jobs": 2},
            }.get(mode, {})
            m = run(**opt)
            b = m.run_info["budget"]
            row = dict(
                seed=seed,
                fold=i,
                score=m.score,
                key=m.selection,
                seconds=perf_counter() - start,
                fits=b["cv_fits_used"],
                cap=b["cv_fits_allowed"],
            )
            if mode in ("diagnose", "pair"):
                full = run("exhaustive")
                values = {
                    r.pipeline: float(r.cv)
                    for r in full.results.itertuples()
                    if r.status == "final"
                }
                row.update(
                    full=full.selection,
                    full_score=full.score,
                    regret=sign * (full.score - m.score),
                    agreement=m.selection == full.selection,
                    cv_regret=sign * (values[full.selection] - values[m.selection]),
                    scores={
                        r.pipeline: r.scores
                        for r in full.results.itertuples()
                        if r.status == "final"
                    },
                )
                if mode == "diagnose":
                    row["alt"] = run("exhaustive", 1000).selection
                    row["eliminations"] = []
                    for frac in (0.2, 0.5):
                        pilot = [
                            e for e in m.run_info["events"] if e.get("fraction") == frac
                        ]
                        dropped, rho = ranks(pilot, values, sign)
                        row["eliminations"] += dropped
                        row[str(frac)] = rho
            rows.append(row)
    return dict(data=name, cls=cls, mode=mode, version=sk.__version__, runs=rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path.cwd())
    p.add_argument("--modes", nargs="+", default=["diagnose"])
    p.add_argument("--data", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [(n, m, str(args.source.resolve())) for n in args.data for m in args.modes]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(evaluate, jobs):
            path = args.out / f"{row['data']}-{row['mode']}.json"
            path.write_text(json.dumps(row, allow_nan=False))
    print(len(jobs) * 4, "outer records")


if __name__ == "__main__":
    main()
