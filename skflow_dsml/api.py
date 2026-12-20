"""Unified estimator facade and JSON refits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import storage
from .dataset import Dataset
from .predictor import Predictor, Rows
from .provenance import environment, fingerprint
from .recipe import compile_graph


class AutoML:
    """CPU estimator for classification or regression on named features."""

    def __init__(self, task: str = "classification", **options: Any) -> None:
        """Store Study settings without training."""
        self.task = task
        self.options = options
        self._model: Predictor | None = None

    def fit(self, x: pd.DataFrame, y: Any) -> AutoML:
        """Train on aligned features and labels. Complexity follows Study.run."""
        if isinstance(y, pd.Series) and not y.index.equals(x.index):
            raise ValueError("Misaligned labels")
        name = "__target__"
        while name in x:
            name += "_"
        frame = x.copy()
        frame[name] = y
        self._model = Dataset(frame).train(name, self.task, **self.options)
        return self

    def save(self, path: str | Path) -> None:
        """Save trained weights and input fields, e.g. fitted.save("run.skf")."""
        self.model.save(path)

    @classmethod
    def load(cls, path: str | Path) -> AutoML:
        """Restore trusted weights, e.g. fitted = AutoML.load("run.skf")."""
        model = storage.load(path)
        settings = model.run_info["config"].copy()
        settings.pop("target")
        obj = cls(**settings)
        obj._model = model
        return obj

    @property
    def model(self) -> Predictor:
        """Return fitted model or reject premature inference."""
        if self._model is None:
            raise RuntimeError("Call fit first")
        return self._model

    def __repr__(self) -> str:
        """Show fitted status without displaying data or weights."""
        return repr(self._model) if self._model else f"AutoML({self.task}, unfitted)"

    def predict(self, rows: Rows) -> Any:
        """Predict through the shared schema contract."""
        return self.model.predict(rows)

    def predict_proba(self, rows: Rows) -> pd.DataFrame:
        """Return probabilities for classifiers."""
        return self.model.predict_proba(rows)

    def explain(self, rows: Rows) -> pd.DataFrame:
        """Return feature masking effects."""
        return self.model.explain(rows)


def refit(data: Dataset, report: str | Path) -> Predictor:
    """Verify and refit the winner. O(B+P+F+Q) time, O(np+M+S) space."""
    doc = json.loads(Path(report).read_text(encoding="utf-8"))
    info = doc["run"]
    expected = environment()
    version = info["environment"].get("skflow")
    if version in ("0.5.0a1", "0.6.0", "0.7.0", "0.8.0", "0.9.0"):
        expected["skflow"] = version
    if info.get("budget", {}).get("refit_count") == 0:
        raise ValueError("Partial fit cannot be replayed. Load the saved .skf weights.")
    if (
        expected != info["environment"]
        or fingerprint(data.frame) != info["data_sha256"]
    ):
        raise ValueError(
            "Environment or dataset changed. Retrain on the intended version."
        )
    study = data.workflow(**info["config"])
    if version in ("0.5.0a1", "0.6.0", "0.7.0"):
        study.log_target = study.robust_scale = study.controls = False
    if version in ("0.5.0a1", "0.6.0"):
        study.forest_trees = 60 if version == "0.5.0a1" else 40
        study.train_mask = 0.0
        study.features.legacy = True
        study.imbalanced = False
    compile_graph(info["graph"], study.features.graph)
    study.features.graph = info["graph"]
    key = doc["pipeline"]
    if key == "vote/soft":
        study.members = info["members"]
        if len(study.members) != 3 or not set(study.members) <= set(
            study.plan().pipeline
        ):
            raise ValueError("Unknown voting members. Use an original recipe.")
    if key != info["leaderboard"][0]["pipeline"] or (
        key not in ("median/baseline", "vote/soft")
        and key not in set(study.plan().pipeline)
    ):
        raise ValueError("Unknown recipe")
    pipeline = study.fit_candidate(key)
    if pipeline is None or doc["fields"] != list(study.a):
        raise ValueError("Invalid recipe or fields")
    score = float(study.measure(study.v, pipeline.predict(study.b)))
    model = Predictor(
        pipeline,
        list(study.a),
        study.num,
        key,
        score,
        pd.DataFrame(doc["candidates"]),
        study.warnings,
        study.cls,
        study.rules,
    )
    model.run_info = info
    return model
