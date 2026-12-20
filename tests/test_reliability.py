"""Check protection against noisy tuning and leakage of the holdout."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from skflow_dsml import Study
from skflow_dsml.selection import protect_default


@pytest.mark.parametrize("cls", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_safety(cls: bool, enabled: bool) -> None:
    """A tuned improvement below one paired SE must not win."""
    base = dict(status="final", pipeline="median/linear", scores=[0.6] * 3, cv=0.6)
    scores = np.array([0.6, 0.6, 0.6]) + np.array([0.2, -0.2, 0.03]) * (
        1 if cls else -1
    )
    trial = dict(
        status="final",
        pipeline="median/linear@1",
        scores=scores.tolist(),
        cv=scores.mean(),
    )
    result = protect_default([trial, base], cls, enabled)
    assert result[0] is (base if enabled else trial)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_independent(task: str) -> None:
    x, y = make_classification(240, weights=[0.88, 0.12], random_state=1)
    d = pd.DataFrame(x, columns=[str(i) for i in range(20)]).assign(y=y)
    f = Study(d, "y" if task == "classification" else "1", task, trials=2)
    if f.cls:
        assert f.parameters("forest")[1] == {"class_weight": "balanced"}
    m = f.run()
    ev = m.run_info["expected"]
    assert ev["score"] == pytest.approx(m.score)
    assert ev["ci95"][0] <= m.score <= ev["ci95"][1]
    if f.cls:
        assert np.mean(list(ev["recall"].values())) == pytest.approx(m.score)
        assert 0 <= ev["macro_f1"] <= 1
