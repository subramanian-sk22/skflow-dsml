"""Two-seed development ablations, with no deployment dependencies."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def trial(study: Any, mode: str, core: Any) -> Any:
    """Change exactly one aspect of estimator construction."""
    if mode == "greedy":
        return greedy(study)
    build = core.build

    def modified(name: str, *args: Any) -> Any:
        model = build(name, *args)
        if (
            mode == "log"
            and not study.cls
            and study.u.min() >= 0
            and study.u.skew() > 1
        ):
            return TransformedTargetRegressor(
                regressor=model, func=np.log1p, inverse_func=np.expm1
            )
        if mode == "scaling" and name in ("linear", "knn"):
            return make_pipeline(RobustScaler(with_centering=False), model)
        return model

    with patch.object(core, "build", modified):
        return study.run()


def greedy(study: Any) -> Any:
    """Use cached validation predictions to greedily add up to four members."""
    fit = study.fit_candidate
    store: dict[str, dict[int, np.ndarray]] = {}

    def predict(model: Any, x: Any) -> np.ndarray:
        return model.predict_proba(x) if study.cls else model.predict(x)

    def capture(key: str, fold: int = -1) -> Any:
        model = fit(key, fold)
        if model is not None and fold >= 0:
            store.setdefault(key, {})[fold] = predict(
                model, study.a.iloc[study.folds[fold][1]]
            )
        return model

    with patch.object(study, "fit_candidate", capture):
        result = study.run()
    labels = np.unique(study.u)

    def unpack(a: np.ndarray) -> np.ndarray:
        return labels[a.argmax(axis=1)] if study.cls else a

    def score(keys: list[str]) -> float:
        return float(
            np.mean(
                [
                    study.measure(
                        study.u.iloc[v],
                        unpack(np.mean([store[k][j] for k in keys], axis=0)),
                    )
                    for j, (_, v) in enumerate(study.folds)
                ]
            )
        ) * (1 if study.cls else -1)

    members = [result.selection]
    candidates = sorted(k for k, v in store.items() if len(v) == len(study.folds))
    for _ in range(4):
        own = score(members)
        best, k = max((score(members + [x]), x) for x in candidates)
        if best <= own + 1e-12:
            break
        members.append(k)
    predictions = {k: predict(fit(k), study.b) for k in set(members)}
    vote = unpack(np.mean([predictions[k] for k in members], axis=0))
    return SimpleNamespace(
        selection="+".join(members),
        score=float(study.measure(study.v, vote)),
        run_info=result.run_info,
    )
