"""Stress protocols and fold-local category and text features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from demo import tickets
from skflow_dsml import AutoML, Study, train


@pytest.mark.parametrize("value", [-0.1, 1.0, 2.0])
def test_bad_mask(value: float) -> None:
    with pytest.raises(ValueError, match="train_mask"):
        train(tickets(), "resolved", train_mask=value)


@pytest.mark.parametrize("value", [1, 255, 2.5])
def test_bad_cap(value: float) -> None:
    with pytest.raises(ValueError, match="category_cap"):
        train(tickets(), "resolved", category_cap=value)


@pytest.mark.parametrize("mode", ["words", "chars", "both"])
def test_words(mode: str) -> None:
    f = tickets(n=120)[["note", "resolved"]]
    m = train(f, "resolved", text="note", text_mode=mode, models=["linear"])
    scores = m.run_info["stress_tests"]
    assert set(scores) == {"10%", "20%", "30%", "column"}
    assert scores["column"]["field"] == "note"
    for result in scores.values():
        assert m.score - result["score"] == pytest.approx(result["drop"])


@pytest.mark.parametrize("family", ["hist", "linear"])
def test_categories(family: str, tmp_path: Path) -> None:
    df = load_iris(as_frame=True).frame
    df["cat"] = [str(i // 3) for i in range(len(df))]
    df.loc[0, "cat"] = None
    f = Study(df, "target", "classification", models=[family], category_cap=6)
    m = f.run()
    x = f.b.assign(cat="unseen")
    if family == "hist":
        assert m.pipeline[-1].is_categorical_[-1]
    else:
        assert m.pipeline[0].transform(x).shape[1] <= 10
    m.save(tmp_path / "mixed.skf")
    with pytest.warns(UserWarning):
        loaded = AutoML.load(tmp_path / "mixed.skf")
    np.testing.assert_array_equal(m.predict(x), loaded.predict(x))


def test_masking_rows() -> None:
    f = Study(
        load_iris(as_frame=True).frame, "target", "classification", train_mask=0.1
    )
    tr, va = f.folds[0]
    _, matrix, y = f._transform("median", 0)
    assert matrix.shape[0] == len(tr) + len(tr) // 4
    assert set(y.index).isdisjoint(f.u.iloc[va].index)


def test_mean_guard() -> None:
    rng = np.random.default_rng(9)
    f = pd.DataFrame(rng.normal(size=(140, 8)), columns=list("abcdefgh"))
    f.loc[::5, "a"] = np.nan
    m = train(f, "b", task="regression")
    assert "mean/linear" in set(m.results.pipeline)
