"""CPU model registry. Example: build('forest', True, 42, 1, {})."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    LogisticRegression,
    Ridge,
    RidgeClassifier,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass(frozen=True)
class Family:
    """Classifier, regressor, fixed defaults and discrete sampling space."""

    classifier: Any
    regressor: Any
    defaults: dict[str, Any]
    space: dict[str, tuple[Any, ...]]
    complexity: int


TREE_SPACE = {"max_depth": (4, 8, 12, None), "min_samples_leaf": (1, 2, 4, 8)}
REGISTRY = {
    "linear": Family(LogisticRegression, Ridge, {}, {}, 1),
    "forest": Family(
        RandomForestClassifier,
        RandomForestRegressor,
        {"n_estimators": 60},
        TREE_SPACE,
        5,
    ),
    "extra": Family(
        ExtraTreesClassifier, ExtraTreesRegressor, {"n_estimators": 48}, TREE_SPACE, 5
    ),
    "hist": Family(
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        {"max_iter": 60, "early_stopping": False},
        {"learning_rate": (0.05, 0.1, 0.2), "max_leaf_nodes": (7, 15, 31)},
        5,
    ),
    "boost": Family(
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        {"n_estimators": 40},
        {"learning_rate": (0.05, 0.1, 0.2), "max_depth": (1, 2, 3)},
        5,
    ),
    "svm_linear": Family(SVC, SVR, {"kernel": "linear"}, {"C": (0.1, 1.0, 5.0)}, 2),
    "svm_rbf": Family(
        SVC,
        SVR,
        {"kernel": "rbf"},
        {"C": (0.5, 2.0, 8.0), "gamma": ("scale", "auto")},
        4,
    ),
    "knn": Family(
        KNeighborsClassifier,
        KNeighborsRegressor,
        {"n_neighbors": 3},
        {"n_neighbors": (3, 5, 9), "weights": ("uniform", "distance")},
        3,
    ),
    "nb": Family(GaussianNB, None, {}, {"var_smoothing": (1e-9, 1e-7, 1e-5)}, 1),
    "ridge": Family(
        RidgeClassifier, Ridge, {"solver": "lsqr"}, {"alpha": (0.1, 1.0, 10.0)}, 1
    ),
    "sgd": Family(
        SGDClassifier,
        SGDRegressor,
        {"max_iter": 1500},
        {"alpha": (0.0001, 0.001, 0.01)},
        1,
    ),
    "tree": Family(
        DecisionTreeClassifier, DecisionTreeRegressor, {"max_depth": 6}, TREE_SPACE, 2
    ),
}


def variants(name: str, cls: bool, trials: int, seed: int) -> list[dict[str, Any]]:
    """Sample without replacement from the Cartesian grid in O(grid size)."""
    from sklearn.model_selection import ParameterGrid

    space = REGISTRY[name].space
    if name == "linear":
        space = {"C" if cls else "alpha": (0.1, 0.5, 2.0, 10.0)}
    options = list(ParameterGrid(space))
    rng = np.random.default_rng(seed + list(REGISTRY).index(name))
    return [{}] + [options[i] for i in rng.permutation(len(options))[: trials - 1]]


def build(name: str, cls: bool, seed: int, jobs: int, params: dict[str, Any]) -> Any:
    """Build an unfitted seeded estimator in O(1) registry lookup time."""
    if name == "baseline":
        return (
            DummyClassifier(strategy="most_frequent")
            if cls
            else DummyRegressor(strategy="median")
        )
    spec = REGISTRY[name]
    factory = spec.classifier if cls else spec.regressor
    if factory is None:
        raise ValueError(f"{name} cannot regress. Use a regression family.")
    settings = {**spec.defaults, **params}
    if name == "linear":
        settings.update(
            dict(
                solver="newton-cg",
                max_iter=1500,
                class_weight=params.get("class_weight", "balanced"),
            )
            if cls
            else dict(solver="lsqr")
        )
    if name == "sgd" and cls:
        settings["loss"] = "log_loss"
    if name.startswith("svm") and cls:
        settings["probability"] = True
    model = factory(**settings)
    keys = model.get_params(deep=False)
    if "random_state" in keys:
        model.set_params(random_state=seed)
    if "n_jobs" in keys:
        model.set_params(n_jobs=jobs)
    if name == "ridge" and cls:
        return CalibratedClassifierCV(model, cv=2, n_jobs=1)
    return model


def parse_budget(value: float | str | None) -> float | None:
    """Parse seconds or a suffix such as '60s' or '2m'."""
    if value is None:
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(s|m)?", str(value))
    if not match or not 0 < float(match[1]) < float("inf"):
        raise ValueError("Invalid time_budget. Use positive seconds, e.g. '60s'.")
    return float(match[1]) * (60 if match[2] == "m" else 1)
