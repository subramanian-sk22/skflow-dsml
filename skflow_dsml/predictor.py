"""Schema-bound inference and masking explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, TypeAlias

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .reporting import Report, write_report
from .rules import Rules, normalize

Rows: TypeAlias = pd.DataFrame | Sequence[dict[str, Any]] | dict[str, Any]


class Predictor:
    """Selected fitted pipeline and its evaluation metadata."""

    def __init__(
        self,
        pipeline: Pipeline,
        fields: list[str],
        num: list[str],
        key: str,
        score: float,
        table: pd.DataFrame,
        warnings: list[str],
        cls: bool,
        rules: Rules,
    ) -> None:
        """Attach a training result without copying estimator weights."""
        self.rules = rules
        self.run_info: dict[str, Any] = {}
        self.pipeline, self.fields, self.num = pipeline, fields, num
        self.selection, self.winner, self.score = key, key.split("/")[1], score
        self.results, self.warnings, self.cls = table, warnings, cls

    def __repr__(self) -> str:
        """Show the selected method, holdout metric and feature count."""
        metric = "balanced accuracy" if self.cls else "MAE"
        return (
            f"SKFlow({self.selection}, {len(self.fields)} fields, "
            f"{metric}={self.score:.4f})"
        )

    def view(self) -> Report:
        """Use model.view() in a notebook for a rich report."""
        return Report(self.summary())

    def permutation_importance(
        self, rows: Rows, y: Sequence[Any], repeats: int = 3
    ) -> pd.DataFrame:
        """Measure score drop on labeled rows, e.g. m.permutation_importance(x,y)."""
        from sklearn.metrics import balanced_accuracy_score, mean_absolute_error

        frame = self._prepare(rows)
        if (
            len(y) != len(frame)
            or repeats < 1
            or (isinstance(y, pd.Series) and not y.index.equals(frame.index))
        ):
            raise ValueError(
                "Align labels to prediction rows and use positive repeats."
            )
        metric = balanced_accuracy_score if self.cls else mean_absolute_error
        rng = np.random.default_rng(self.run_info["config"]["seed"])
        base = metric(y, self.pipeline.predict(frame))
        rows_out = []
        for name in self.fields:
            tmp = frame.copy()
            scores = []
            for _ in range(repeats):
                tmp[name] = rng.permutation(frame[name].to_numpy())
                scores.append(metric(y, self.pipeline.predict(tmp)))
            rows_out.append(
                dict(
                    feature=name,
                    importance=(base - np.mean(scores)) * (1 if self.cls else -1),
                )
            )
        return pd.DataFrame(rows_out).sort_values("importance", ascending=False)

    def reasons(self, rows: Rows) -> pd.Series:
        """Explain each row with the largest masking effect, e.g. m.reasons(batch)."""
        x = self._prepare(rows)

        def response(frame: pd.DataFrame) -> np.ndarray:
            """Use class probabilities or one continuous response."""
            if self.cls:
                return self.pipeline.predict_proba(frame)
            return self.pipeline.predict(frame)[:, None]

        base = response(x)
        changes = []
        for name in self.fields:
            masked = x.copy()
            masked[name] = pd.Series(
                np.nan, index=x.index, dtype=float if name in self.num else object
            )
            changes.append(np.abs(response(masked) - base).max(axis=1))
        unit = "class probability" if self.cls else "prediction"
        reasons = []
        for delta in np.transpose(changes):
            k = int(delta.argmax())
            reasons.append(
                f"Masking {self.fields[k]} changed the {unit} by {delta[k]:.4f}."
                if delta[k]
                else "No single masked feature changed this prediction."
            )
        return pd.Series(reasons, index=x.index, name="reason")

    def save(self, path: str | Path) -> None:
        """Persist the fitted pipeline to a private file, e.g. m.save("model.skf")."""
        from .storage import save

        save(self, path)

    def improve(self, data, *, max_attempts=3):
        """Tune using the original dataset without retaining raw rows."""
        from .optimization import improve_model

        return improve_model(self, data, max_attempts=max_attempts)

    def confidence(self, rows, calibration, *, coverage=0.9):
        from .optimization import confidence

        return confidence(self, rows, calibration, coverage=coverage)

    def export_code(self, path):
        from .portable import export_code

        return export_code(self, path)

    def dashboard(self, path):
        from .portable import dashboard

        return dashboard(self, path)

    def diagnose(self) -> dict[str, Any]:
        """Flag instability and masking damage. O(w) time and space for w warnings."""
        notes = self.warnings.copy()
        r = self.results.iloc[0]
        gap = (r.train - r.cv) * (1 if self.cls else -1) if pd.notna(r.train) else None
        threshold = 0.10 if self.cls else 0.25 * max(r.cv, 1e-10)
        if gap is not None and gap > threshold:
            notes.append(
                "Possible overfitting. Compare simpler models or reduce tree depth."
            )
        if r.stress_damage > threshold:
            notes.append("Sensitive to missing inputs. Test missingness indicators.")
        if r.spread > threshold:
            notes.append("Unstable folds. Try repeated validation with more samples.")
        if self.winner == "baseline":
            notes.append(
                "Dummy baseline selected. Review features and resource penalties."
            )
        return dict(
            training=r.train if pd.notna(r.train) else None,
            validation=r.cv,
            stress=r.stress,
            holdout=self.score,
            warnings=notes,
            train_validation_gap=gap,
        )

    def _prepare(self, rows: Rows) -> pd.DataFrame:
        """Reorder and validate features. O(np) time and space."""
        frame = pd.DataFrame([rows] if isinstance(rows, dict) else rows)
        if (
            frame.empty
            or frame.columns.has_duplicates
            or set(frame) != set(self.fields)
        ):
            raise ValueError(
                f"Invalid batch of {len(frame)} rows. Provide nonempty rows "
                f"with unique fields {self.fields}. Missing "
                f"{sorted(set(self.fields) - set(frame))}."
            )
        self.rules.check(frame)
        return normalize(frame.loc[:, self.fields], self.num)

    def predict_many(self, rows: Rows) -> pd.Series:
        """Predict with original index. O(np+Q) time, O(np+S) space."""
        x = self._prepare(rows)
        return pd.Series(self.pipeline.predict(x), index=x.index, name="prediction")

    def predict(self, rows: Rows) -> Any:
        """Return a scalar for one mapping, otherwise an indexed prediction series."""
        values = self.predict_many(rows)
        return values.iloc[0] if isinstance(rows, dict) else values

    def predict_proba(self, rows: Rows) -> pd.DataFrame:
        """Class probabilities in estimator order. O(np+Q) time and O(np+S+nc) space."""
        if not self.cls:
            raise TypeError("Probabilities require classification")
        x = self._prepare(rows)
        return pd.DataFrame(
            self.pipeline.predict_proba(x),
            index=x.index,
            columns=self.pipeline.classes_,
        )

    def mask_effect(self, x: pd.DataFrame) -> pd.DataFrame:
        """Mask normalized features. O(p(np+Q)) time and O(np+S) space."""
        original = self.pipeline.predict(x)
        effects = []
        for name in self.fields:
            masked = x.copy()
            masked[name] = (
                np.nan
                if name in self.num
                else pd.Series(np.nan, index=x.index, dtype=object)
            )
            pred = self.pipeline.predict(masked)
            delta = pred != original if self.cls else np.abs(pred - original)
            effects.append({"feature": name, "change": float(delta.mean())})
        return pd.DataFrame(effects).sort_values(
            "change", ascending=False, kind="stable"
        )

    def explain(self, rows: Rows) -> pd.DataFrame:
        """Validate once then mask even required features for internal diagnostics."""
        return self.mask_effect(self._prepare(rows))

    def sensitivity(self, row: dict[str, Any]) -> pd.DataFrame:
        """Detailed single-row changes. O(p(np+Q)) time, O(np+S) space."""
        x = self._prepare(row)
        original = self.pipeline.predict(x)[0]
        changes = []
        for field in self.fields:
            if pd.isna(row[field]):
                continue
            altered = x.copy()
            altered[field] = (
                np.nan
                if field in self.num
                else pd.Series(np.nan, index=x.index, dtype=object)
            )
            value = self.pipeline.predict(altered)[0]
            changes.append(
                dict(
                    hidden=field,
                    original=original,
                    prediction=value,
                    change=int(value != original)
                    if self.cls
                    else abs(value - original),
                )
            )
        return pd.DataFrame(
            changes, columns=["hidden", "original", "prediction", "change"]
        ).sort_values("change", ascending=False)

    def summary(self) -> dict[str, Any]:
        """Return serializable metrics and recipe. O(c) extra time and space."""
        return dict(
            pipeline=self.selection,
            metric="balanced_accuracy" if self.cls else "MAE",
            fields=self.fields,
            diagnosis=self.diagnose(),
            run=self.run_info,
            candidates=self.results.astype(object)
            .where(self.results.notna(), None)
            .to_dict("records"),
        )

    def report(self, path: str | Path) -> None:
        """Write JSON or Markdown selected by suffix."""
        write_report(self.summary(), path)

    def interactive(self) -> None:
        """Prompt for a single local prediction."""
        row = {c: input(c + ": ").strip() or np.nan for c in self.fields}
        print("Prediction:", self.predict(row))
        print(self.sensitivity(row).to_string(index=False))
