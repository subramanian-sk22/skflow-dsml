"""CPU budgets, validation-only tuning and model comparison."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .analysis import read_frame
from .insights import Table
from .predictor import Predictor
from .provenance import fingerprint
from .study import Study

GOALS = {
    "speed": "quick",
    "accuracy": "thorough",
    "balanced": "balanced",
    "low_memory": "quick",
    "low_power": "quick",
}


def hardware() -> dict[str, int]:
    """Detect online CPU count and physical memory where the OS exposes it."""
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20
    except (AttributeError, ValueError, OSError):
        ram = 0
    return {"cpus": os.cpu_count() or 1, "physical_mb": max(0, ram)}


def allocate(settings: dict, goal: str, resources: str | None, rows: int) -> dict:
    if goal not in GOALS or resources not in (None, "auto"):
        raise ValueError(f"Choose resources='auto' and optimization from {list(GOALS)}")
    defaults = {}
    if resources:
        hw = hardware()
        defaults["n_jobs"] = 1 if rows < 2000 else min(4, max(1, hw["cpus"] // 2))
        if hw["physical_mb"] and hw["physical_mb"] < 8192:
            defaults["ram_mb"] = max(1, hw["physical_mb"] // 4)
    if goal in ("low_power", "low_memory"):
        defaults.update(n_jobs=1, cache_size=1, max_candidates=1)
        if goal == "low_memory":
            defaults["ram_mb"] = min(256, defaults.get("ram_mb", 256))
    if goal == "speed":
        defaults["policy"] = "adaptive"
    return {**defaults, **settings}


def find(data: Table, target: str, **kwargs):
    """Return a compatible, ordered plan without fitting any model."""
    from .quickstart import train

    return train(data, target, mode="suggestion", **kwargs)


def overfitting_check(model: Predictor) -> dict:
    diagnosis = model.diagnose()
    gap = diagnosis["train_validation_gap"]
    limit = 0.1 if model.cls else 0.25 * max(diagnosis["validation"], 1e-10)
    return dict(
        gap=gap,
        threshold=float(limit),
        flagged=None if gap is None else bool(gap > limit),
    )


def improve_model(model: Predictor, data: Table, *, max_attempts: int = 3) -> Predictor:
    """Try challengers on identical development folds. Only refit an accepted winner."""
    f = read_frame(data)
    info = model.run_info
    if fingerprint(f) != info["data_sha256"]:
        raise ValueError(
            "Supply the original data including row order, index and types"
        )
    if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
        raise ValueError("Use one to five attempts")
    cfg = info["config"].copy()
    if (
        cfg.get("seconds")
        or cfg.get("time_budget")
        or not info["budget"]["refit_count"]
    ):
        raise ValueError("Use a completed run without a deadline for paired tuning")
    original = float(info["leaderboard"][0]["cv"])
    best = original
    winner = None
    log = []
    ranking = list(
        dict.fromkeys(
            r["pipeline"].split("/")[1].split("@")[0]
            for r in info["leaderboard"]
            if r["status"] == "final"
        )
    )
    leaders = ranking[:2] or cfg["models"][:2]
    trials = min(16, cfg["trials"] + 3)
    attempts = [
        dict(
            models=leaders,
            trials=trials,
            max_candidates=2 * trials,
            policy="exhaustive",
        ),
        dict(engineer=not cfg.get("engineer", False)),
        dict(indicators=True, selector="variance", robust_scale=True),
        dict(models=leaders, trials=trials, engineer=True, max_candidates=2 * trials),
        dict(ensemble=model.cls, trials=trials, max_candidates=12, policy="exhaustive"),
    ]
    for change in attempts[:max_attempts]:
        study = Study(f, **{**cfg, **change})
        if study.scheme != info["scheme"] or len(study.a) != info["development"]:
            raise ValueError("Incompatible split protocol")
        try:
            study.compare()
        except ValueError as exc:
            log.append(dict(change=change, error=str(exc)))
            continue
        score = float(study.board[0]["cv"])
        log.append(dict(change=change, cv=score, pipeline=study.board[0]["pipeline"]))
        if (score - best) * (1 if model.cls else -1) > 1e-12:
            winner, best = study, score
    result = model if winner is None else winner.run()
    result.run_info["improvement"] = dict(
        previous_holdout=model.score,
        selected_holdout=result.score,
        previous_cv=original,
        selected_cv=best,
        accepted=winner is not None,
        attempts=log,
    )
    result.run_info["mode"] = info.get("mode", "automatic")
    return result


def ensemble(models: list[Predictor], rows: pd.DataFrame, *, weights=None) -> pd.Series:
    """Weighted soft classification vote or weighted regression mean."""
    if len(models) < 2 or len({m.cls for m in models}) != 1:
        raise ValueError("Combine at least two models for the same task")
    w = np.asarray(weights if weights is not None else np.ones(len(models)), float)
    if (
        w.shape != (len(models),)
        or not np.isfinite(w).all()
        or min(w) < 0
        or not w.sum()
    ):
        raise ValueError(
            "Use one finite nonnegative weight per model with positive sum"
        )
    if len({m.run_info["config"]["target"] for m in models}) != 1:
        raise ValueError("Targets differ")
    if models[0].cls:
        arrays = [m.predict_proba(rows) for m in models]
        labels = arrays[0].columns
        if any(set(a.columns) != set(labels) for a in arrays):
            raise ValueError("Class labels differ")
        probs = np.average([a[labels].to_numpy() for a in arrays], axis=0, weights=w)
        values = labels.to_numpy()[probs.argmax(axis=1)]
    else:
        values = np.average([m.predict_many(rows) for m in models], axis=0, weights=w)
    return pd.Series(values, index=rows.index, name="prediction")


def confidence(
    model: Predictor, rows: pd.DataFrame, calibration: Table, *, coverage: float = 0.9
) -> pd.DataFrame:
    """Temperature-scale probabilities or form split conformal MAE intervals."""
    from scipy.optimize import minimize_scalar
    from scipy.special import softmax
    from sklearn.metrics import log_loss

    f = read_frame(calibration)
    target = model.run_info["config"]["target"]
    if target not in f or len(f) < 10 or f[target].isna().any() or not 0 < coverage < 1:
        raise ValueError(
            "Use independent labeled calibration rows (>=10) and 0<coverage<1"
        )
    if fingerprint(f) == model.run_info["data_sha256"]:
        raise ValueError("Reserve separate calibration observations before training")
    x, y = f.drop(columns=target), f[target]
    if model.cls:
        scores = model.predict_proba(x)
        if set(y) != set(scores.columns):
            raise ValueError("Calibration must cover all model classes")
        logits = np.log(scores.to_numpy().clip(1e-15, 1))
        fit = minimize_scalar(
            lambda t: log_loss(y, softmax(logits / t, axis=1), labels=scores.columns),
            bounds=(0.05, 20),
            method="bounded",
        )
        pred = model.predict_proba(rows)
        return pd.DataFrame(
            softmax(np.log(pred.to_numpy().clip(1e-15, 1)) / fit.x, axis=1),
            index=pred.index,
            columns=pred.columns,
        )
    k = int(np.ceil((len(y) + 1) * coverage))
    if k > len(y) or not np.isfinite(y.astype(float)).all():
        raise ValueError("Need more finite calibration observations at this coverage")
    err = np.abs(y.to_numpy(float) - model.predict_many(x).to_numpy())
    radius = np.partition(err, k - 1)[k - 1]
    p = model.predict_many(rows)
    return pd.DataFrame(dict(prediction=p, lower=p - radius, upper=p + radius))
