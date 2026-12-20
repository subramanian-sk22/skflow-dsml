"""Beginner workflow. Example: train("tickets.csv", "resolved", text="note")."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from .analysis import Analysis, read_frame
from .dataset import Dataset
from .memory import experiments, location, record, remember
from .optimization import GOALS, allocate
from .predictor import Predictor
from .registry import REGISTRY

PRESETS = {
    "quick": dict(models=["linear", "forest"], max_candidates=2, trials=1),
    "balanced": dict(
        models=["linear", "svm_rbf", "hist", "extra", "forest"],
        trials=2,
        max_candidates=7,
        indicators=True,
        ngrams=True,
    ),
    "thorough": dict(
        models=list(REGISTRY),
        max_candidates=36,
        trials=3,
        indicators=True,
        iterative=True,
        ngrams=True,
        ensemble=True,
    ),
}


def config_values(path: str | Path | None) -> dict[str, Any]:
    """Read JSON or a flat YAML mapping using JSON scalars and bare strings."""
    if path is None:
        return {}
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        result = json.loads(text)
    else:
        result = {}
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            name, sep, raw = line.partition(":")
            value = raw.strip()
            if not sep or not value or name in result or not name.isidentifier():
                raise ValueError(f"Bad configuration line {line!r}. Use key: value.")
            try:
                result[name] = json.loads(value)
            except json.JSONDecodeError:
                if value[0] in "[{!&*":
                    raise ValueError(
                        "Unsupported YAML. Use inline JSON arrays."
                    ) from None
                result[name] = value
    if set(result) & {"history", "memory", "frame", "target", "config"}:
        raise ValueError("Pass file paths and target directly, outside configuration.")
    return result


def infer(y: pd.Series) -> str:
    """Treat small repeated integer label sets as classes and floats as regression."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if y.nunique() <= min(20, len(y) // 5) and (y.dropna() % 1 == 0).all():
        return "classification"
    return "regression"


def train(
    path_or_dataframe: str | Path | pd.DataFrame,
    target: str,
    preset: str | None = None,
    time_budget: float | str | None = None,
    *,
    task: str | None = None,
    config: str | Path | None = None,
    mode: str | None = None,
    optimization: str | None = None,
    resources: str | None = None,
    memory: bool | str | Path = False,
    **overrides: Any,
) -> Predictor | Analysis:
    """Fit once, e.g. train(frame, "label", preset="quick")."""
    options = config_values(config)
    started = perf_counter()
    optimization = optimization or options.pop("optimization", "balanced")
    resources = resources or options.pop("resources", None)
    options.pop("optimization", None)
    options.pop("resources", None)
    configured = options.pop("preset", GOALS.get(optimization, "balanced"))
    selected_mode = options.pop("mode", "automatic")
    mode = selected_mode if mode is None else mode
    if mode not in ("automatic", "manual", "suggestion"):
        raise ValueError("Choose automatic, manual or suggestion mode")
    preset = preset or configured
    if preset not in PRESETS:
        raise ValueError(
            f"Unknown preset {preset}. Choose quick, balanced or thorough."
        )
    frame = read_frame(path_or_dataframe)
    if target not in frame or not frame.columns.is_unique:
        raise ValueError(
            f"Check unique headers for {target!r} in {len(frame)} rows. Check headers."
        )
    selected = options.pop("task", None)
    settings = {**PRESETS[preset], **options, **overrides}
    if mode == "manual":
        if not overrides.get("models", options.get("models")):
            raise ValueError("Manual mode requires explicit models")
        settings = {**{"policy": "exhaustive", "trials": 1}, **options, **overrides}
    if mode != "manual" and optimization in ("low_power", "low_memory"):
        settings["max_candidates"] = overrides.get(
            "max_candidates", options.get("max_candidates", 1)
        )
    settings = allocate(settings, optimization, resources, len(frame))
    if time_budget is not None:
        settings["time_budget"] = time_budget
    kind = task or selected or infer(frame[target])
    study = Dataset(frame).workflow(target, kind, **settings)
    if memory:
        if (
            not isinstance(path_or_dataframe, pd.DataFrame)
            and location(memory).resolve() == Path(path_or_dataframe).resolve()
        ):
            raise ValueError("Memory must be separate from the dataset")
        study.prior_runs = [r for r in experiments(memory) if "pipeline" in r]
    if mode == "suggestion":
        plan = study.plan()
        return study.describe(plan[plan.eligible].iloc[: study.limit].pipeline.tolist())
    try:
        model = study.run()
    except (ValueError, TimeoutError, MemoryError) as exc:
        if memory:
            record(
                memory,
                dict(
                    task=kind,
                    digest=study.digest,
                    error=type(exc).__name__,
                    seconds=perf_counter() - started,
                ),
            )
        raise
    if memory:
        remember(model, memory, perf_counter() - started)
    model.run_info["mode"] = mode
    return model
