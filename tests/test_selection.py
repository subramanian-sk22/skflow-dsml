"""Generalization, budgets, feature isolation, audit and ensemble checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from demo import tickets
from skflow_dsml import Dataset, Study, refit
from skflow_dsml.selection import choose, promote


def numeric() -> pd.DataFrame:
    """Return a reproducible three-family voting fixture."""
    x, y = make_classification(120, n_features=8, n_informative=4, random_state=0)
    return pd.DataFrame(x, columns=list("abcdefgh")).assign(target=y)


@pytest.mark.parametrize("policy", ["confidence", "legacy", "exhaustive"])
def test_promotions(policy: str) -> None:
    """Retain a plausible rival and a final-round wildcard."""
    rows = [
        dict(pipeline="median/" + name, utility=u, se=0.02, est_MB=1, status="final")
        for name, u in zip(["forest", "linear", "tree", "knn"], [0.9, 0.89, 0.6, 0.4])
    ]
    assert (
        len(promote(rows, policy, True))
        == {"confidence": 3, "legacy": 2, "exhaustive": 4}[policy]
    )
    assert choose(rows)[0]["pipeline"] == "median/linear"
    assert len(promote(rows, "confidence", False)) == 2


@pytest.mark.parametrize("selector", [None, "variance", "mutual_info"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_feature_fit(selector: str | None, task: str) -> None:
    """Ensure each fold trains its own transforms using development rows only."""
    frame = numeric()
    frame.loc[::8, "a"] = np.nan
    f = Study(
        frame,
        "target" if task == "classification" else "c",
        task,
        models=["linear"],
        selector=selector,
        indicators=True,
        iterative=True,
        policy="exhaustive",
    )
    first = f.fit_candidate("median/linear", 0)
    second = f.fit_candidate("median/linear", 1)
    imp = first[0].named_transformers_["num"][0]
    assert imp.statistics_[0] == pytest.approx(f.a.iloc[f.folds[0][0]].a.median())
    assert first[0] is not second[0] and len(imp.indicator_.features_) == 1
    assert "iterative/linear" in set(f.run().results.pipeline)


def test_soft_vote(tmp_path: Path) -> None:
    """Only keep votes that improve held-out fold accuracy, including on replay."""
    d = Dataset(numeric())
    m = d.train(
        "target",
        "classification",
        models=["linear", "tree", "nb"],
        policy="exhaustive",
        ensemble=True,
        train_mask=0,
    )
    assert m.selection == "vote/soft"
    assert m.results.iloc[0].cv > m.results.iloc[1:].cv.max()
    path = tmp_path / "m.json"
    m.report(path)
    rows = d.frame[m.fields]
    pd.testing.assert_frame_equal(
        m.predict_proba(rows), refit(d, path).predict_proba(rows)
    )


def test_smaller_ensemble() -> None:
    """Ignore ensembling when fewer than three distinct families qualify."""
    m = Dataset(numeric()).train(
        "target", "classification", ensemble=True, models=["linear"]
    )
    assert not m.run_info["members"]


def test_native() -> None:
    """Preserve missing values for native boosting."""
    d = numeric()
    d.loc[::3, "b"] = np.nan
    f = Study(d, "target", "classification", models=["hist"])
    assert list(f.plan().pipeline) == ["native/hist"]
    assert np.isnan(f.fit_candidate("native/hist")[0].transform(f.a)).any()
    assert np.isfinite(f.run().score)


@pytest.mark.parametrize("mitigate", [True, False])
def test_groups(mitigate: bool) -> None:
    """Report confidence bounds on an audit attribute excluded from predictors."""
    f = Study(
        tickets(n=300),
        "resolved",
        "classification",
        text="note",
        exclude=["when"],
        audit="region",
        mitigate=mitigate,
        disparity=0,
        models=["linear", "knn"],
        ngrams=True,
        selector="variance",
    )
    m = f.run()
    assert ("region" not in m.fields) and (f.groups is not None) == mitigate
    assert any("disparity" in w for w in m.warnings)
    for row in m.run_info["audit"]["groups"]:
        assert row["ci95"][0] <= row["error"] <= row["ci95"][1]
    assert (
        m.pipeline[0].named_transformers_["text"][-1].transformer_list[1][0] == "chars"
    )


def test_regression_confidence() -> None:
    """Regression reports a nonnegative lower error bound."""
    d = numeric().assign(group=np.arange(120) % 2)
    m = Dataset(d).train(
        "a", "regression", audit="group", min_group=2, models=["linear"]
    )
    assert m.run_info["audit"]["groups"][0]["ci95"][0] >= 0


@pytest.mark.parametrize(
    "options",
    [
        dict(disparity=-1),
        dict(mitigate=True),
        dict(policy="bad"),
        dict(selector="mutual_info", text="note"),
    ],
)
def test_settings(options: dict) -> None:
    """Invalid settings must fail early."""
    with pytest.raises(ValueError):
        Study(tickets(), "resolved", "classification", **options)


def test_measured_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop promoting over-budget candidates and retain a viable alternative."""
    import tracemalloc

    f = Study(
        numeric(), "target", "classification", ram_mb=64, models=["linear", "tree"]
    )
    peaks = iter([1, 80, 1, 1, 1])
    monkeypatch.setattr(
        tracemalloc, "get_traced_memory", lambda: (0, next(peaks) * 2**20)
    )
    budget = f.run().run_info["budget"]
    assert "median/linear" in budget["skipped"]
    assert budget["peak_allocations_MiB"]["median/linear"] == 80


def test_old_weights() -> None:
    """Four original weights remain valid with zero gap cost."""
    f = Study(numeric(), "target", "classification", weights=(0.7, 0.2, 0.05, 0.05))
    assert f.weights[-1] == 0


def test_capped_family_diversity() -> None:
    """Multiple imputation variants cannot crowd out a predictive family."""
    frame = numeric()
    frame.loc[::5, "b"] = np.nan
    study = Study(
        frame,
        "a",
        "regression",
        trials=3,
        models=["forest", "linear", "extra"],
        max_candidates=3,
    )
    keys = study.plan().pipeline.head(3)
    assert {k.split("/")[1] for k in keys} == {"forest", "linear", "extra"}
    study.compare()
    assert sum(row["decision"] == "search" for row in study.ranking) == 3
