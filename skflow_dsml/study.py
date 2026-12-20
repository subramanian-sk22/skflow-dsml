"""Resource planning, split-local fits and model selection."""

from __future__ import annotations

import heapq
import json
import sys
import time
import tracemalloc
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.pipeline import Pipeline

from .analysis import Analysis, analyze
from .budget import Worker, peak_mb, subset
from .diagnostics import audit_groups, expected
from .features import Features
from .predictor import Predictor
from .provenance import environment, fingerprint
from .racing import anchors, race
from .recipe import recipe
from .registry import REGISTRY, build, parse_budget, variants
from .reporting import history_rows, iter_history
from .rules import Rules, normalize
from .search import Record, halving
from .selection import SoftVote
from .selection import family as family_name
from .validation import partition


class Study:
    """Single-use development split, fold cache and frozen comparison."""

    def __init__(
        self,
        frame: pd.DataFrame,
        target: str,
        task: str,
        history: str | Path | None = None,
        *,
        ram_mb: float | None = None,
        memory_ceiling_mb: float | None = None,
        seconds: float | None = None,
        mask: float = 0.2,
        weights: Sequence[float] = (0.65, 0.2, 0.05, 0.05, 0.05),
        max_candidates: int | None = None,
        group: str | None = None,
        time_col: str | None = None,
        seed: int = 42,
        text: str | None = None,
        ranges: dict[str, Sequence[float]] | None = None,
        audit: str | None = None,
        min_group: int = 10,
        exclude: Sequence[str] = (),
        strict: bool = False,
        stable: bool = True,
        models: Sequence[str] = ("linear", "forest"),
        required: Sequence[str] = (),
        allowed: dict[str, Sequence[Any]] | None = None,
        gap: int = 0,
        top_k: int = 3,
        cache_size: int = 4,
        progress: bool = False,
        policy: str = "confidence",
        one_se: bool | None = None,
        indicators: bool = False,
        iterative: bool = False,
        ngrams: bool = False,
        text_mode: str | None = None,
        train_mask: float | None = 0.0,
        engineer: bool = False,
        log_target: bool = True,
        robust_scale: bool = True,
        category_cap: int = 64,
        selector: str | None = None,
        ensemble: bool = False,
        disparity: float = 0.10,
        mitigate: bool = False,
        measure_memory: bool = False,
        trials: int = 1,
        n_jobs: int = 1,
        time_budget: float | str | None = None,
    ) -> None:
        """Validate inputs and isolate holdout. O(np+n log n) time, O(np) space."""
        if (
            type(trials) is not int
            or not 1 <= trials <= 16
            or (type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1)
        ):
            raise ValueError("Choose trials from 1 to 16 and n_jobs positive or -1.")
        if text_mode not in (None, "both", "chars", "words") or (
            train_mask is not None and not 0 <= train_mask < 1
        ):
            raise ValueError("Use words, chars or both and train_mask in [0,1).")
        if type(category_cap) is not int or not 2 <= category_cap <= 254:
            raise ValueError("Use a category_cap of 2 to 254 per field.")
        self.log_target = log_target
        self.robust_scale = robust_scale
        self.adaptive = train_mask is None
        ngrams = ngrams or text_mode is not None
        self.one_se = len(frame) < 5000 if one_se is None else one_se
        self.trials, self.n_jobs = trials, n_jobs
        if memory_ceiling_mb is not None and (
            not np.isfinite(memory_ceiling_mb)
            or memory_ceiling_mb <= 0
            or sys.platform not in ("darwin", "linux")
        ):
            raise ValueError("Use a positive memory ceiling on macOS or Linux.")
        self.ceiling = memory_ceiling_mb
        self.worker: Worker | None = None
        self.elapsed_worker = self.worker_rss = 0.0
        self.pilot_scores: dict[str, float] = {}
        self.partial = False
        self.fraction = 1.0
        self.estimates: dict[str, Record] = {}
        self.backups: dict[str, Pipeline] = {}
        self.duration = parse_budget(time_budget)
        self.deadline: float | None = None
        if seconds is not None:
            raise ValueError(
                "Use max_candidates instead of seconds for deterministic search"
            )
        if any(type(v) is not int or v < 1 for v in (top_k, cache_size)) or (
            type(seed) is not int or not 0 <= seed < 2**32
        ):
            raise ValueError("Invalid seed, cache size or top_k")
        if target not in frame or not target:
            raise ValueError(
                f"Missing target {target!r} in {len(frame)} rows. Check headers."
            )
        self.top_k = top_k
        self.rules = Rules(dict(ranges or {}), dict(allowed or {}), required)
        if task not in ("classification", "regression"):
            raise ValueError("Choose classification or regression")
        self.task, self.cls = task, task == "classification"
        self.history = Path(history) if history else None
        if policy not in (
            "legacy",
            "confidence",
            "adaptive",
            "exhaustive",
            "pilots",
        ) or selector not in (
            None,
            "variance",
            "mutual_info",
        ):
            raise ValueError("Unknown policy or selector. Use confidence and variance.")
        if disparity < 0 or not np.isfinite(disparity) or (mitigate and not audit):
            raise ValueError("Weighting needs audit. Disparity must be nonnegative.")
        self.policy, self.iterative, self.ensemble = (
            policy,
            iterative,
            ensemble and self.cls,
        )
        self.disparity = disparity
        self.forest_trees = 40
        self.peaks: dict[str, float] = {}
        self.progress = progress and sys.stderr.isatty()
        self.monitor = measure_memory or ram_mb is not None
        self.skipped: dict[str, str] = {}
        self.votes: dict[str, list[Any]] = {}
        self.members: list[str] = []
        self.board: list[Record] = []
        self.weights = np.array(weights, dtype=float, copy=True)
        if self.weights.shape == (4,):
            self.weights = np.append(self.weights, 0.0)
        if (
            self.weights.shape != (5,)
            or not np.isfinite(self.weights).all()
            or min(self.weights) < 0
            or self.weights.sum() <= 0
            or not 0 < mask < 1
        ):
            raise ValueError("Use 4 or 5 valid weights and 0 < mask < 1.")
        self.weights /= self.weights.sum()
        self.mask, self.limit = mask, max_candidates
        if any(
            t is not None and (not np.isfinite(t) or t <= 0)
            for t in (ram_mb, seconds, max_candidates)
        ):
            raise ValueError("Budgets must be positive")
        if max_candidates is not None and type(max_candidates) is not int:
            raise ValueError("max_candidates must be an integer")
        if not frame.columns.is_unique or not all(
            isinstance(c, str) and c for c in frame
        ):
            raise ValueError("Use unique string column names")
        if group is not None and time_col is not None:
            raise ValueError("Choose either group or time_col")
        if (
            isinstance(exclude, str)
            or isinstance(models, str)
            or not models
            or not set(models) <= REGISTRY.keys()
            or len(set(models)) != len(models)
        ):
            raise ValueError("Use sequences for exclude and distinct supported models")
        if not isinstance(min_group, int) or min_group < 2:
            raise ValueError("min_group must be at least two")
        self.seed, self.text, self.models, self.ranges = (
            seed,
            text,
            models,
            dict(ranges or {}),
        )
        self.config = dict(
            target=target,
            task=task,
            seed=seed,
            group=group,
            time_col=time_col,
            text=text,
            ranges=self.ranges,
            audit=audit,
            min_group=min_group,
            exclude=list(exclude),
            strict=strict,
            stable=stable,
            allowed=self.rules.allowed,
            required=list(required),
            gap=gap,
            top_k=top_k,
            cache_size=cache_size,
            trials=trials,
            n_jobs=n_jobs,
            time_budget=time_budget,
            models=list(models),
            ram_mb=ram_mb,
            memory_ceiling_mb=memory_ceiling_mb,
            seconds=seconds,
            max_candidates=max_candidates,
            mask=mask,
            weights=list(weights),
            policy=policy,
            one_se=self.one_se,
            indicators=indicators,
            iterative=iterative,
            ngrams=ngrams,
            train_mask=train_mask,
            engineer=engineer,
            log_target=log_target,
            robust_scale=robust_scale,
            text_mode=text_mode,
            category_cap=category_cap,
            selector=selector,
            ensemble=ensemble,
            disparity=disparity,
            mitigate=mitigate,
            measure_memory=measure_memory,
        )
        self.digest = fingerprint(frame)
        self._comparison: pd.DataFrame | None = None
        self._model: Predictor | None = None
        self.warnings: list[str] = []
        if frame.duplicated().any():
            self.warnings.append(
                "Repeated rows detected. Check for overlap between splits."
            )
        y = frame[target] if self.cls else pd.to_numeric(frame[target])
        reserved = {c for c in [group, time_col, audit, *exclude] if c is not None}
        if target in reserved or not reserved <= set(frame.columns):
            raise ValueError("Invalid reserved column")
        x = frame.drop(columns=[target, *reserved])
        if not set(self.ranges) <= set(x) or (text is not None and text not in x):
            raise ValueError("Text and range rules must name input features")
        self.rules.check(x)
        if pd.api.types.is_numeric_dtype(y) and np.isinf(y).any():
            raise ValueError("Infinite target")
        if y.isna().any() or y.nunique() < 2 or x.empty:
            raise ValueError(
                f"Invalid {target!r} in {len(y)} rows "
                f"({y.isna().sum()} missing). Provide features and at "
                "least two distinct labels with no missing targets."
            )
        if len(y) < 20 or (self.cls and y.value_counts().min() < 5):
            raise ValueError("Use at least 20 samples and five per class")
        self.train_idx, self.test_idx, self.folds = partition(
            frame, y, self.cls, group, time_col, seed, gap
        )
        a, b = x.iloc[self.train_idx], x.iloc[self.test_idx]
        self.u, self.v = y.iloc[self.train_idx], y.iloc[self.test_idx]
        self.audit_values = (
            None if audit is None else frame[audit].iloc[self.test_idx].copy()
        )
        self.groups = frame[audit].iloc[self.train_idx] if mitigate else None
        if self.groups is not None and self.groups.isna().any():
            raise ValueError("Missing audit groups. Fill or remove before weighting.")
        self.min_group = min_group
        for col in a:
            if a[col].astype(object).eq(self.u.astype(object)).fillna(False).all():
                if strict:
                    raise ValueError(f"Possible leakage: {col} copies the target")
                self.warnings.append(
                    f"Possible leakage: {col} matches the target on every training row."
                )
        self.num = [c for c in a.select_dtypes(include="number") if c != text]
        self.cat = [c for c in a if c not in self.num and c != text]
        self.a, self.b = normalize(a, self.num), normalize(b, self.num)
        self.train_mask = (
            (0.1 if self.a.isna().any().any() else 0.0)
            if train_mask is None
            else train_mask
        )
        self.controls = (
            self.adaptive
            and trials > 1
            and category_cap == 64
            and (self.train_mask > 0 or bool(self.cat))
            and all(self.a[c].nunique() < category_cap for c in self.cat)
        )
        n, p = a.shape
        if self.cls and self.u.value_counts(normalize=True).min() < 0.1:
            self.warnings.append("Rare class detected. Check per-class recall.")
        if any(a[c].nunique() > 0.9 * n for c in self.cat):
            self.warnings.append("High-cardinality text. Check for identifiers.")
        self.profile = np.array(
            [
                np.log10(n),
                np.log10(p),
                len(self.cat) / p,
                self.a.isna().mean().mean(),
                np.log10(self.u.nunique()) if self.cls else 0,
            ]
        )
        self.ram = ram_mb if ram_mb is not None else 2048.0
        self.imbalanced = (
            self.cls and self.u.value_counts().max() > 2 * self.u.value_counts().min()
        )
        self.metric = "balanced_accuracy" if self.cls else "MAE"
        self.measure = balanced_accuracy_score if self.cls else mean_absolute_error
        if selector == "mutual_info" and (text or self.cat):
            raise ValueError(
                "Use variance for sparse features. MI needs numeric input."
            )
        self.features = Features(
            self.num,
            self.cat,
            text,
            recipe(self.num, self.cat, text),
            seed,
            self.cls,
            indicators,
            ngrams,
            selector,
            text_mode or "both",
            category_cap,
        )
        self.features.engineer = engineer
        self.prior_runs: list[dict] = []
        self._cached = lru_cache(maxsize=cache_size)(self._transform)
        self._blocks = lru_cache(maxsize=cache_size)(self._prepare_block)
        self._scores: dict[str, list[list[float]]] = {}
        self._elapsed: dict[str, float] = {}
        self._targets: dict[tuple[int, bool], tuple[Any, Any, Any]] = {}
        self.fit_count = 0
        self.scheme = (
            "grouped"
            if group is not None
            else "expanding window"
            if time_col is not None
            else "stratified"
            if self.cls
            else "random"
        )

    def parameters(self, name: str) -> list[dict[str, Any]]:
        """Include a class-weight alternative on imbalanced development data."""
        options = variants(name, self.cls, self.trials, self.seed)
        if (
            self.cls
            and self.trials > 1
            and name in ("linear", "forest", "extra", "tree", "svm_rbf", "svm_linear")
            and self.imbalanced
        ):
            options[1] = dict(class_weight=None if name == "linear" else "balanced")
        return options

    def describe(self, keys: list[str]) -> Analysis:
        """Profile normalized development rows and the actual capped search."""
        frame = self.a.copy(deep=False)
        target = self.config["target"]
        frame[target] = self.u
        report = analyze(frame, target, task=self.task, text=self.text)
        families = list(dict.fromkeys(family_name(k) for k in keys))
        advice = report.advice[:-1] + [
            "Planned families in search order — " + ", ".join(families)
            if keys
            else "No eligible candidates. Review model types and RAM."
        ]
        return replace(
            report,
            validation=self.scheme,
            candidates=keys,
            suggested_models=families,
            advice=advice,
        )

    def plan(self) -> pd.DataFrame:
        """Rank metadata only. O(np+h+c log c) time, O(np+h+c) space for h past runs."""
        n, p = self.a.shape
        width = (
            ((3072 if self.features.ngrams else 2048) if self.text is not None else 0)
            + len(self.num)
            + sum(
                min(self.features.category_cap, self.a[c].nunique() + 1)
                for c in self.cat
            )
        )
        if self.features.engineer:
            width += 2 * len(self.num) + min(16, len(self.num))
        base = 8 * n * width * 4 / 2**20
        preferred = "linear" if width >= 20 or self.ram < 512 else "forest"
        strategies = ["median"]
        if self.num and self.a[self.num].isna().any().any():
            strategies += ["mean", "knn"]
            if self.iterative:
                strategies.insert(1, "iterative")
        if self.a.isna().any().any():
            strategies.append("drop")
        past = {}
        if self.history and self.history.exists():
            for r in iter_history(self.history):
                if (
                    r["task"] != self.task
                    or r.get("pipeline", "").endswith("/baseline")
                    or (
                        "mask" in r
                        and (
                            r["mask"] != self.mask
                            or not np.allclose(
                                list(r["weights"]) + [0.0] * (5 - len(r["weights"])),
                                self.weights,
                            )
                        )
                    )
                ):
                    continue
                dist = float(np.linalg.norm(self.profile - r["profile"]))
                key = r.get("pipeline") or "median/" + r["winner"]
                past[tuple(r["profile"])] = (dist, key)
        for r in self.prior_runs:
            if r["task"] == self.task and r["digest"] != self.digest:
                dist = float(np.linalg.norm(self.profile - r["profile"]))
                past[tuple(r["profile"])] = (dist, r["pipeline"])
        near = heapq.nsmallest(5, past.values())
        rows = []
        for method in strategies:
            for name in self.models:
                reason = ""
                strategy = method
                if name == "hist" and self.features.selector is None:
                    if method != "median":
                        continue
                    strategy = "native"
                if self.groups is not None and name == "knn":
                    reason = "cannot weight KNN"
                if not self.cls and REGISTRY[name].regressor is None:
                    reason = "classification only"
                if (name == "nb" and (self.text or self.cat)) or (
                    name == "hist"
                    and (self.text or (self.cat and self.features.selector))
                ):
                    reason = "requires dense numeric input"
                if method == "knn" and n > 3000:
                    reason = "KNN imputation row cap"
                mb = base + (
                    n * 60 * 160 / 2**20 if name in ("forest", "extra", "boost") else 0
                )
                if method == "knn":
                    mb += 16 * n * n / 2**20
                for index, params in enumerate(self.parameters(name)):
                    key = strategy + "/" + name + (f"@{index}" if index else "")
                    votes = sum(1 / (1 + d) for d, k in near if k == key)
                    rows.append(
                        dict(
                            pipeline=key,
                            est_MB=mb,
                            params=params,
                            eligible=not reason and mb <= self.ram,
                            skip=reason,
                            history_vote=votes,
                            priority=votes
                            + 0.65
                            * (not self.cls and method == "mean" and name == "linear")
                            + 0.4 * (name == preferred)
                            + 0.1 * (method == "median")
                            - 0.05 * mb / self.ram
                            - index * 0.08,
                        )
                    )
        plan = pd.DataFrame(rows).sort_values(["eligible", "priority"], ascending=False)
        if self.trials > 1 and self.policy != "legacy":
            # Reserve one slot per eligible family before any repeat.
            families = plan.pipeline.map(family_name)
            plan["repeat"] = families.duplicated()
            plan = plan.sort_values(
                ["eligible", "repeat", "priority"],
                ascending=[False, True, False],
                kind="stable",
            )
        return plan.reset_index(drop=True)

    def _transform(
        self, method: str, fold: int
    ) -> tuple[Pipeline, Any, pd.Series] | None:
        """Fit on one training partition. LRU hit O(1), miss O(P), space O(kS).

        P is preprocessing cost, S fitted transform plus matrix size, k cache
        capacity. A study owns its cache. Fold -1 denotes development refit.
        """
        idx = self.folds[fold][0] if fold >= 0 else np.arange(len(self.a))
        x, y = self.a.iloc[idx], self.u.iloc[idx]
        if method == "drop":
            keep = ~x.isna().any(axis=1).to_numpy()
            x, y = x.iloc[keep], y.iloc[keep]
            if len(y) < 2 or (self.cls and y.nunique() != self.u.nunique()):
                return None
        control = method == "control"
        pre = (
            replace(self.features, legacy=True).build("median")
            if control
            else self.features.build(method)
        )
        matrix = pre.fit_transform(x, y)
        if self.train_mask and not control and method != "drop" and self.fraction == 1:
            from scipy import sparse

            rng = np.random.default_rng(self.seed + 173 + fold)
            rows = rng.choice(len(x), max(1, len(x) // 4), replace=False)
            extra = x.iloc[rows]
            masked = extra.mask(rng.random(extra.shape) < self.train_mask)
            transformed = pre.transform(masked)
            join = sparse.vstack if sparse.issparse(matrix) else np.vstack
            matrix = join([matrix, transformed])
            y = pd.concat([y, y.iloc[rows]])
        return pre, matrix, y

    def _method(self, key: str) -> str:
        """Keep v0.6 median defaults separate from augmented fold caches."""
        if self.controls and key in ("median/linear", "median/forest"):
            return "control"
        return key.split("/")[0]

    def fit_candidate(self, key: str, fold: int = -1) -> Pipeline | None:
        """Fit one estimator. O(P+F) time, O(S+M) space for transform and model."""
        if self.ceiling and self.worker is None:
            self.worker = Worker()
            try:
                return self.fit_candidate(key, fold)
            finally:
                self._close()
        if self.worker is not None:
            if self.deadline and time.perf_counter() >= self.deadline:
                raise TimeoutError("Time budget spent before fit")
            result = self.worker.run(self, key, fold)
            if result is not None:
                self.fit_count += 1
            return result
        if key == "vote/soft":
            return SoftVote([self.fit_candidate(k, fold) for k in self.members])
        method, name = key.split("/")
        data = self._cached(self._method(key), fold)
        if data is None:
            return None
        pre, matrix, y = data
        family, _, idx = name.partition("@")
        params = self.parameters(family)[int(idx)] if idx else {}
        if family == "hist" and method == "native" and self.features.cat:
            params["categorical_features"] = [False] * len(self.features.num) + [
                True
            ] * len(self.features.cat)
        if family == "forest":
            params["n_estimators"] = self.forest_trees
        if self.fraction < 1 and family in ("forest", "extra", "boost", "hist"):
            field = "max_iter" if family == "hist" else "n_estimators"
            params[field] = round(
                self.fraction * params.get(field, REGISTRY[family].defaults[field])
            )
        if (
            family in ("boost", "hist")
            and not self.features.legacy
            and len(y) >= 100
            and (
                not self.cls
                or y.value_counts().min() >= 5
                and y.nunique() <= len(y) // 10
            )
        ):
            params.update(n_iter_no_change=6)
            if family == "hist":
                params["early_stopping"] = True
        if family == "knn" and len(y) < params.get("n_neighbors", 3):
            return None
        if family == "ridge" and self.cls and y.value_counts().min() < 2:
            return None
        opts = {}
        if self.groups is not None and family != "baseline":
            g = self.groups.iloc[self.folds[fold][0]] if fold >= 0 else self.groups
            if method == "drop":
                raw = self.a.iloc[self.folds[fold][0]] if fold >= 0 else self.a
                g = g.iloc[~raw.isna().any(axis=1).to_numpy()]
            if len(g) < len(y):
                rows = np.random.default_rng(self.seed + 173 + fold).choice(
                    len(g), len(y) - len(g), replace=False
                )
                g = pd.concat([g, g.iloc[rows]])
            counts = g.value_counts()
            opts["sample_weight"] = (
                len(g) / len(counts) / g.map(counts).astype(float)
            ).to_numpy()
        model = build(family, self.cls, self.seed, self.n_jobs, params)
        control = key in (
            "median/linear",
            "median/forest",
            "mean/linear",
            "median/baseline",
        )
        logged = (
            self.log_target
            and not control
            and not self.cls
            and y.min() >= 0
            and y.skew() > 1
        )
        if self.robust_scale and not control and family in ("linear", "knn"):
            from sklearn.preprocessing import RobustScaler

            if "sample_weight" in opts:
                opts["model__sample_weight"] = opts.pop("sample_weight")
            model = Pipeline(
                [("scale", RobustScaler(with_centering=False)), ("model", model)]
            )
        if logged:
            from sklearn.compose import TransformedTargetRegressor

            from .features import invert_log, log_values

            model = TransformedTargetRegressor(
                regressor=model, func=log_values, inverse_func=invert_log
            )

        if (
            not logged
            and family in ("forest", "extra")
            and self.fraction == 1
            and self.worker is None
            and self.n_jobs == 1
            and len(y) >= 500
        ):
            count = model.n_estimators
            model.set_params(warm_start=True, n_estimators=count // 2).fit(
                matrix, y, **opts
            )
            model.set_params(n_estimators=count)
        model.fit(matrix, y, **opts)
        # Preserve a fixed accumulation order for probability and regression sums.
        if family in ("forest", "extra") and self.n_jobs != 1:
            predictor = model.regressor_ if logged else model
            predictor.set_params(n_jobs=1)
        self.fit_count += 1
        return Pipeline([*pre.steps, ("estimator", model)])

    def evaluate(self, key: str, budget: int) -> Record | None:
        """Check observed allocations after each fit and skip over-budget trials."""
        own = self.monitor and not tracemalloc.is_tracing()
        if own:
            tracemalloc.start()
        try:
            row = self._evaluate(key, budget)
        except TimeoutError:
            self.skipped[key] = "time budget, fit worker terminated"
            self._close()
            return None
        except MemoryError as exc:
            if self.ceiling:
                self._close()
                self.skipped[key] = str(exc) or "worker ceiling"
                return None
            self.skipped[key] = "allocation failed"
            return None
        finally:
            if self.monitor:
                peak = tracemalloc.get_traced_memory()[1] / 2**20
                self.peaks[key] = max(self.peaks.get(key, 0.0), peak)
            if own:
                tracemalloc.stop()
        if self.monitor and self.peaks[key] > self.ram:
            if key == "median/baseline":
                raise ValueError("Reference exceeds RAM budget. Increase ram_mb.")
            self.skipped[key] = "measured allocation exceeds budget"
            return None
        return row

    def _prepare_block(self, method: str, fold: int) -> Any:
        """Transform train, validation and stress once per method and fold."""
        tr, va = self.folds[fold]
        valid = self.a.iloc[va]
        masked = valid.mask(
            np.random.default_rng(self.seed + 59 + fold).random(valid.shape) < self.mask
        )
        prepared = self._cached(method, fold)
        assert prepared is not None
        pre, _, _ = prepared
        return pre.transform(
            pd.concat([self.a.iloc[tr], valid, masked], ignore_index=True)
        )

    def _fold_metric(self, fold: int, train: bool, prediction: Any) -> float:
        """Reuse true labels and class counts. O(n) time and space per fold."""
        key = (fold, train)
        if key not in self._targets:
            y = self.u.iloc[self.folds[fold][0 if train else 1]].to_numpy()
            ids = pd.factorize(y, sort=True)[0] if self.cls else None
            self._targets[key] = y, ids, np.bincount(ids) if self.cls else None
        y, ids, counts = self._targets[key]
        pred = np.asarray(prediction).reshape(-1)
        if not self.cls and not np.isfinite(pred.astype(float)).all():
            raise ValueError("Non-finite prediction")
        if pred.shape != y.shape:
            raise ValueError("Prediction length does not match the fold")
        if self.cls:
            return float(np.mean(np.bincount(ids, weights=(pred == y)) / counts))
        return float(np.mean(np.abs(y.astype(float) - pred.astype(float))))

    def _evaluate(self, key: str, budget: int) -> Record | None:
        """Reuse previously scored folds. O(d(P+F+Q)) time and O(S+M+f) space.

        d is new folds, f total folds and Q inference cost per fold.
        """
        start = time.perf_counter()
        scores = self._scores.setdefault(key, [])
        for i in range(len(scores), budget):
            if self.deadline is not None and time.perf_counter() >= self.deadline:
                self.skipped[key] = "time budget"
                return None
            tr, va = self.folds[i]
            if self.progress:
                done = int(20 * self.fit_count / self.max_fits)
                estimate = (
                    (time.perf_counter() - self.started)
                    * (self.max_fits - self.fit_count)
                    / max(1, self.fit_count)
                )
                left = (
                    f"{max(0, self.deadline - time.perf_counter()):.1f}s left"
                    if self.deadline
                    else f"~{estimate:.1f}s left"
                )
                print(
                    f"[{'=' * done}{'.' * (20 - done)}] {key} {left}", file=sys.stderr
                )
            if key == "median/baseline" and self.policy != "legacy":
                train_y = self.u.iloc[tr]
                val = train_y.mode().iloc[0] if self.cls else train_y.median()
                train_score = self.measure(train_y, np.full(len(tr), val))
                score = self.measure(self.u.iloc[va], np.full(len(va), val))
                scores.append([train_score, score, score])
                continue
            model = self.fit_candidate(key, i)
            if model is None:
                return None
            if self.duration or self.ceiling:
                self.backups[key] = model
            if not (
                self.duration or self.ceiling or self.monitor or self.ensemble
            ) and self.policy in ("confidence", "adaptive", "exhaustive"):
                block = self._blocks(self._method(key), i)
                train_pred, valid_pred, masked_pred = np.split(
                    model[-1].predict(block), [len(tr), len(tr) + len(va)]
                )
                scores.append(
                    [
                        self._fold_metric(i, True, train_pred),
                        self._fold_metric(i, False, valid_pred),
                        self._fold_metric(i, False, masked_pred),
                    ]
                )
                continue
            valid, actual = self.a.iloc[va], self.u.iloc[va]
            masked = valid.mask(
                np.random.default_rng(self.seed + 59 + i).random(valid.shape)
                < self.mask
            )
            if self.ensemble and not key.endswith("/baseline"):
                self.votes.setdefault(key, []).append(
                    (model.predict_proba(valid), model.predict_proba(masked))
                )
            scores.append(
                [
                    self.measure(self.u.iloc[tr], model.predict(self.a.iloc[tr])),
                    self.measure(actual, model.predict(valid)),
                    self.measure(actual, model.predict(masked)),
                ]
            )
        self._elapsed[key] = self._elapsed.get(key, 0.0) + time.perf_counter() - start
        train, cv, stress = np.mean(scores, axis=0)
        return dict(
            pipeline=key,
            train=train,
            cv=cv,
            stress=stress,
            spread=np.std(scores, axis=0)[1],
            se=float(
                np.std(scores, axis=0, ddof=1)[1] / np.sqrt(budget)
                if budget > 1
                else (0.5 if self.cls else cv) / np.sqrt(len(self.folds[0][1]))
            ),
            scores=[float(value[1]) for value in scores],
            folds=budget,
            loss=self.a.isna().any(axis=1).mean() if key.startswith("drop/") else 0.0,
            seconds=self._elapsed[key],
            est_MB=self._estimates[key],
        )

    def _try_vote(self) -> None:
        """Evaluate a diverse soft vote using cached out-of-fold probabilities."""
        assert self._comparison is not None
        finalists = self._comparison.query("status == 'final'")
        seen = set()
        keys = []
        for key in finalists.sort_values("cv", ascending=False).pipeline:
            name = family_name(key)
            if name not in seen:
                seen.add(name)
                keys.append(key)
            if len(keys) == 3:
                break
        if len(keys) < 3 or sum(self._estimates[k] for k in keys) > self.ram:
            return
        labels = np.unique(self.u)
        scores = []
        for i, (_, va) in enumerate(self.folds):
            probs = np.mean([self.votes[k][i] for k in keys], axis=0)
            scores.append(
                [self.measure(self.u.iloc[va], labels[a.argmax(axis=1)]) for a in probs]
            )
        cv, stress = np.mean(scores, axis=0)
        if cv <= max(finalists.cv.max(), self.board[0]["cv"]):
            return
        self.members = keys
        mb = sum(self._estimates[k] for k in keys)
        row = dict(self.board[0])
        parts = self.weights * np.array([cv, stress, -mb / self.ram, 0.0, 0.0])
        row.update(
            pipeline="vote/soft",
            cv=cv,
            stress=stress,
            train=None,
            gap=None,
            loss=0.0,
            est_MB=mb,
            stress_damage=cv - stress,
            spread=np.std(scores, axis=0)[0],
            utility=float(parts.sum()),
            components=parts.tolist(),
            status="ensemble",
            seconds=sum(self._elapsed[k] for k in keys),
            se=np.std(scores, axis=0, ddof=1)[0] / np.sqrt(len(scores)),
        )
        self.board = [row, *self.board][: self.top_k]
        self._comparison = pd.DataFrame([row, *self._comparison.to_dict("records")])

    def _close(self) -> None:
        """Release the optional worker promptly."""
        if self.worker:
            self.worker.close()
            self.worker = None

    def _screen(self, keys: list[str]) -> tuple[list[str], list[Record]]:
        """Rank on 20% then 50% of one training fold. O(c) trials, O(n+c) indices."""
        events: list[Record] = []
        if self.policy not in ("confidence", "adaptive", "pilots") or (
            len(keys) <= 2 and not self.duration
        ):
            return keys, events
        tr, va = self.folds[0]
        valid = self.a.iloc[va]
        actual = self.u.iloc[va]
        for fraction in (0.2, 0.5):
            self.fraction = fraction
            small = subset(tr, self.u, self.cls, fraction, self.seed)
            self.folds.append((small, va))
            scores: dict[str, float] = {}
            try:
                for key in keys:
                    start = time.perf_counter()
                    if self.deadline and start >= self.deadline:
                        self.skipped[key] = "time budget"
                        continue
                    rss = peak_mb()
                    try:
                        fitted = self.fit_candidate(key, len(self.folds) - 1)
                    except (TimeoutError, MemoryError) as exc:
                        self.skipped[key] = (
                            "fit worker terminated: " + type(exc).__name__
                        )
                        self._close()
                        if isinstance(exc, MemoryError):
                            raise ValueError(
                                "Worker exceeded memory. Increase memory_ceiling_mb."
                            ) from exc
                        break
                    if fitted is None:
                        self.skipped[key] = "insufficient pilot rows"
                        continue
                    elapsed = (
                        self.elapsed_worker
                        if self.worker
                        else time.perf_counter() - start
                    )
                    scale = len(tr) / len(small)
                    estimate = max(
                        self._estimates[key],
                        (self.worker_rss if self.worker else peak_mb() - rss) * scale,
                    )
                    self.estimates[key] = dict(
                        seconds=elapsed * scale, peak_MiB=estimate, rows=len(small)
                    )
                    if estimate > self.ram and self.config["ram_mb"] is not None:
                        self.skipped[key] = "pilot memory estimate"
                        continue
                    score = float(self.measure(actual, fitted.predict(valid)))
                    if self.duration:
                        self.backups[key] = fitted
                        self.pilot_scores[key] = score
                    if (
                        self.deadline
                        and time.perf_counter() + elapsed * scale > self.deadline
                    ):
                        self.skipped[key] = "pilot time estimate"
                        continue
                    scores[key] = score
            finally:
                self.folds.pop()
                self._cached.cache_clear()
                self.fraction = 1.0
            ranked = sorted(scores, key=lambda k: scores[k] * (-1 if self.cls else 1))
            if not ranked:
                if self.deadline and self.backups:
                    return [], events
                if self.deadline:
                    raise TimeoutError(
                        "No candidate completed within time_budget. Increase it."
                    )
                raise ValueError("No candidate fits the pilot budget. Increase ram_mb.")
            keep = ranked[: max(3 if self.ensemble else 1, round(len(ranked) / 3))]
            default = next((k for k in ranked if "@" not in k), None)
            # A small pilot can be underdetermined for linear regression.
            if not self.cls and "mean/linear" in scores:
                default = "mean/linear"
            if default and default not in keep:
                if len(keep) > 1:
                    keep.pop()
                keep.append(default)
            if self.policy in ("confidence", "adaptive"):
                keep.extend(k for k in ranked if k in anchors(keys) and k not in keep)
            for k in keys:
                events.append(
                    dict(
                        pipeline=k,
                        folds=0,
                        rows=len(small),
                        fraction=fraction,
                        cv=scores.get(k),
                        status=self.skipped.get(
                            k, "promoted" if k in keep else "eliminated by pilot score"
                        ),
                    )
                )
            keys = keep
        return keys, events

    def _recover(self) -> None:
        """Return an already fitted candidate without launching another fit."""
        self.partial = True
        candidates = {k: v for k, v in self.pilot_scores.items() if k in self.backups}
        for k, values in self._scores.items():
            if values and k in self.backups:
                candidates[k] = float(np.mean([v[1] for v in values]))
        if not candidates:
            raise TimeoutError("No complete fit. Increase time_budget.")
        key = min(candidates, key=lambda k: candidates[k] * (-1 if self.cls else 1))
        cv = candidates[key]
        row = dict(
            pipeline=key,
            cv=cv,
            train=None,
            stress=None,
            stress_damage=0.0,
            spread=0.0,
            folds=len(self._scores.get(key, [])),
            utility=None,
            components=[],
            status="budget fallback",
        )
        self.board = [row]
        self._comparison = pd.DataFrame(self.board)
        self.events = [dict(pipeline=k, status=v) for k, v in self.skipped.items()]
        self.warnings.append(
            "Deadline stopped search. Using a partial fit. Increase time_budget."
        )

    def compare(self) -> pd.DataFrame:
        """Close workers even if validation or scheduling fails."""
        try:
            return self._compare()
        finally:
            self._blocks.cache_clear()
            self._targets.clear()
            self._close()

    def _compare(self) -> pd.DataFrame:
        """Run halving once. Subsequent calls copy O(c) fixed-width records."""
        if self._comparison is None:
            if self.duration is not None:
                self.deadline = time.perf_counter() + self.duration
            plan = self.plan()
            eligible = plan[plan.eligible]
            if eligible.empty:
                raise ValueError(
                    "No compatible candidate fits. Check model types and RAM budget"
                )
            keys = eligible.iloc[: self.limit].pipeline.tolist()
            self.max_fits = (len(keys) + 1) * len(self.folds)
            self.started = time.perf_counter()
            self._estimates = dict(zip(plan.pipeline, plan.est_MB))
            self._estimates["median/baseline"] = float(eligible.est_MB.min())
            plan["decision"] = [
                "search" if k in keys else "candidate cap" if ok else "RAM estimate"
                for k, ok in zip(plan.pipeline, plan.eligible)
            ]
            plan.loc[plan.skip != "", "decision"] = plan.skip
            self.ranking = plan.to_dict("records")
            if self.duration or self.ceiling:
                if self.deadline and self.deadline <= time.perf_counter():
                    raise TimeoutError("Time budget spent during planning.")
                self.worker = Worker()
            if (
                self.policy in ("confidence", "adaptive")
                and len(keys) > 2
                and not (self.duration or self.ceiling or self.monitor)
            ):
                survivors, screen = race(
                    keys,
                    self.evaluate,
                    self.cls,
                    self.ensemble,
                    int(self.u.value_counts().min()) if self.cls else 0,
                    adaptive=self.policy == "adaptive",
                )
            else:
                survivors, screen = self._screen(keys)
            try:
                if not survivors:
                    raise TimeoutError("Insufficient remaining budget")
                self._comparison, self.events, self.board = halving(
                    survivors,
                    self.evaluate,
                    self.weights,
                    self.cls,
                    self.ram,
                    len(self.folds),
                    self.top_k,
                    "legacy" if self.policy == "legacy" else "exhaustive",
                    self.one_se,
                )
            except (TimeoutError, ValueError) as exc:
                if self.ceiling and not self.backups:
                    raise ValueError(
                        "No fit completed. Check memory_ceiling_mb and time_budget."
                    ) from exc
                if not self.duration or not self.backups or not self.skipped:
                    raise
                self._recover()
            self.events = screen + self.events
            if self.skipped:
                self.warnings.append(
                    "Budget or data limits skipped candidates. Check search rounds."
                )
            for event in self.events:
                if event["pipeline"] in self.skipped:
                    event["status"] = self.skipped[event["pipeline"]]
            if self.ensemble and not self.partial:
                self._try_vote()
                self.votes.clear()
            self.budget = dict(
                candidates_used=len(keys),
                candidates_allowed=self.limit or len(eligible),
                cv_fits_used=self.fit_count,
                cv_fits_allowed=(len(keys) + int(self.policy == "legacy"))
                * len(self.folds),
                pilot_estimates=self.estimates,
                ram_limit_MiB=self.ram,
                memory_ceiling_MiB=self.ceiling,
                largest_estimate_MiB=max(self._estimates[k] for k in keys),
                refit_count=len(self.members) or 1,
                cache_hits=self._cached.cache_info().hits,
                time_limit_s=self.duration,
                peak_allocations_MiB=self.peaks,
                skipped=self.skipped,
            )
            self._cached.cache_clear()
        assert self._comparison is not None
        result = self._comparison.copy()
        result["components"] = result["components"].map(list)
        return result

    def _stress(self, fitted: Pipeline, score: float) -> dict[str, Record]:
        """Holdout masks and a column outage. O(4Q+np) time, O(np) space."""
        draws = np.random.default_rng(self.seed + 1109).random(self.b.shape)
        results = {}
        for rate in (0.1, 0.2, 0.3, None):
            if rate is None:
                field = self.b.columns[0]
                x = self.b.copy()
                x[field] = pd.Series(
                    np.nan, index=x.index, dtype=float if field in self.num else object
                )
                key = "column"
            else:
                x = self.b.mask(draws < rate)
                key = f"{rate:.0%}"
            value = float(self.measure(self.v, fitted.predict(x)))
            results[key] = dict(
                score=value,
                drop=(score - value) * (1 if self.cls else -1),
                field=field if rate is None else None,
            )
        return results

    def run(self) -> Predictor:
        """Refit and audit. Search plus O(F+P+p(np+Q)) time, O(S+M+np) space."""
        if self._model is not None:
            return self._model
        table = self.compare()
        key = self.board[0]["pipeline"]
        try:
            if self.partial or (self.deadline and time.perf_counter() >= self.deadline):
                raise TimeoutError("No time for refit")
            if self.duration or self.ceiling:
                self.worker = Worker()
            fitted = self.fit_candidate(key)
        except (TimeoutError, MemoryError):
            if key == "vote/soft":
                self.backups[key] = SoftVote([self.backups[k] for k in self.members])
            if key not in self.backups:
                raise
            fitted = self.backups[key]
            self.budget["refit_count"] = 0
            self.warnings.append(
                "Refit exceeded budget. Using a training fold. Increase the limit."
            )
        finally:
            self._close()
            self.backups.clear()
        self._cached.cache_clear()
        if fitted is None:
            raise ValueError("Invalid final training subset")
        pred = fitted.predict(self.b)
        score = float(self.measure(self.v, pred))
        model = Predictor(
            fitted,
            list(self.a),
            self.num,
            key,
            score,
            table,
            self.warnings,
            self.cls,
            self.rules,
        )
        audit = (
            audit_groups(
                self.audit_values, self.v.to_numpy(), pred, self.cls, self.min_group
            )
            if self.audit_values is not None
            else None
        )
        if audit and audit["gap"] is not None and audit["gap"] > self.disparity:
            self.warnings.append(
                "Group error disparity. Review sizes and try weighting."
            )
        entry = dict(
            task=self.task,
            profile=self.profile.tolist(),
            pipeline=key,
            winner=key.split("/")[1],
            mask=self.mask,
            weights=self.weights.tolist(),
            holdout=score,
            candidates=self.budget["candidates_used"],
            seed=self.seed,
            digest=self.digest,
        )
        history = history_rows(self.history)
        info = dict(
            config=self.config,
            environment=environment(),
            data_sha256=self.digest,
            graph=self.features.graph,
            members=self.members,
            plan=self.ranking,
            analysis=self.describe(
                [r["pipeline"] for r in self.ranking if r["decision"] == "search"]
            ).to_dict(),
            development=len(self.a),
            holdout=len(self.b),
            split_sizes=[[len(t), len(v)] for t, v in self.folds],
            profile=self.profile.tolist(),
            scheme=self.scheme,
            leakage="WARN" if any("leakage" in w for w in self.warnings) else "PASS",
            events=self.events,
            leaderboard=self.board,
            budget=self.budget,
            audit=audit,
            effective_train_mask=self.train_mask,
            protected=sorted(
                anchors(
                    [r["pipeline"] for r in self.ranking if r["decision"] == "search"]
                )
            ),
            stress_tests=self._stress(fitted, score),
            expected=expected(self.v.to_numpy(), pred, self.cls),
            sensitivity=model.mask_effect(self.b).to_dict("records"),
            history=history + [entry],
        )
        if self.history:
            self.history.parent.mkdir(parents=True, exist_ok=True)
            with self.history.open("a", encoding="utf-8") as out:
                print(json.dumps(entry, allow_nan=False), file=out)
        model.run_info = info
        self._model = model
        return model
