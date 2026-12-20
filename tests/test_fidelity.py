"""Selection fidelity, control pipelines and leakage checks."""

import numpy as np
import pytest
from sklearn.datasets import load_iris

from benchmarks.diagnose import ranks
from skflow_dsml import train
from skflow_dsml.racing import anchors, race


def test_rank_order() -> None:
    records = [
        dict(pipeline=str(i), cv=i, status="eliminated", fraction=0.2) for i in range(3)
    ]
    eliminated, rho = ranks(records, {str(i): -i for i in range(3)}, 1)
    assert rho == pytest.approx(-1)
    assert eliminated[0]["pilot"] == 3 and eliminated[0]["full"] == 1


@pytest.mark.parametrize("cls", [True, False])
def test_protected(cls: bool) -> None:
    keys = ["median/forest", "median/linear", "median/extra", "median/tree"]

    def score(key: str, fold: int) -> dict:
        return {
            "cv": float(key.endswith("extra"))
            if cls
            else float(not key.endswith("extra"))
        }

    final, events = race(keys, score, cls, False)
    assert set(final) == set(keys[:3])
    assert sum(r["status"] == "eliminated outside fold margin" for r in events) == 1
    assert anchors(["median/tree"]) == {"median/tree"}
    assert len(race(keys, score, cls, True)[0]) >= 3
    with pytest.raises(ValueError):
        race(keys, lambda k, i: None, cls, False)


def test_full_fold_fidelity() -> None:
    d = load_iris(as_frame=True).frame
    a = train(d, "target", seed=101)
    b = train(d, "target", policy="exhaustive", seed=101)
    full = b.results.set_index("pipeline")
    for row in a.results.itertuples():
        np.testing.assert_array_equal(row.scores, full.loc[row.pipeline, "scores"])
    assert a.run_info["budget"]["cv_fits_used"] <= 21


@pytest.mark.parametrize(
    "name",
    [
        "CPU",
        "Election",
        "Imbalanced",
        "Missing numeric",
        "Zoo",
        "Diabetes",
        "Gapminder",
        "Sparse signal",
    ],
)
def test_regression_guard(name: str) -> None:
    """All selected baseline configurations finish on the original full folds."""
    from benchmarks.run import CLASS, NAMES, cached, dataset

    frame, cls = (cached(name), name in CLASS) if name in NAMES else dataset(name)
    m = train(frame, "target", seed=101, task="classification" if cls else "regression")
    finalists = m.results[m.results.status == "final"].set_index("pipeline")
    for key in ("median/linear", "median/forest"):
        assert len(finalists.loc[key, "scores"]) == 3
        assert key in m.run_info["protected"]
    assert np.isfinite(m.score)


def test_adaptive_masking() -> None:
    """Changing only holdout missingness must never alter augmentation."""
    from skflow_dsml import Study

    d = load_iris(as_frame=True).frame

    def make(**opts):
        return Study(d, "target", "classification", trials=2, seed=103, **opts)

    f = make()
    assert f.train_mask == 0 and make(train_mask=0.1).train_mask == 0.1
    d.iloc[f.test_idx[0], 0] = np.nan
    assert make().train_mask == 0
    d.iloc[f.train_idx[0], 0] = np.nan
    assert make().train_mask == 0
    f = make(train_mask=None)
    assert f.train_mask == 0.1 and make(train_mask=0.0).train_mask == 0
    assert f._method("median/linear") == "control"
    assert f._method("median/linear@1") == "median"
    assert len(f._cached("control", 0)[2]) == len(f.folds[0][0])
    assert len(f._cached("median", 0)[2]) > len(f.folds[0][0])


@pytest.mark.parametrize(
    "name,family,task",
    [("CPU", "extra", "regression"), ("Glass", "knn", "classification")],
)
def test_transform_parity(name: str, family: str, task: str, tmp_path) -> None:
    """Both retained transformations round-trip through the trusted reader."""
    from benchmarks.fetch_data import cached
    from skflow_dsml import AutoML

    df = cached(name)
    m = train(df, "target", task=task, models=[family], trials=1, seed=101)
    file = tmp_path / "transform.skf"
    m.save(file)
    with pytest.warns(UserWarning):
        restored = AutoML.load(file)
    np.testing.assert_array_equal(
        m.predict(df[m.fields]), restored.predict(df[m.fields])
    )
