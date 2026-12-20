"""Estimator compatibility, seeded search and budget checks."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_iris

from skflow_dsml import Dataset
from skflow_dsml.registry import REGISTRY, parse_budget, variants


@pytest.mark.parametrize("name", list(REGISTRY))
@pytest.mark.parametrize("cls", [True, False])
def test_families(name: str, cls: bool) -> None:
    """Fit each family through the shared API, including regression skips."""
    frame = load_iris(as_frame=True).frame
    target = "target" if cls else frame.columns[0]
    flow = Dataset(frame).workflow(
        target, "classification" if cls else "regression", models=[name]
    )
    if name == "nb" and not cls:
        assert not flow.plan().eligible.any()
        return
    model = flow.run()
    assert np.isfinite(model.predict(flow.b)).all()
    if cls:
        np.testing.assert_allclose(
            model.predict_proba(flow.b).sum(axis=1), 1, atol=1e-6
        )
    assert name in model.results.pipeline.str.split("/").str[1].values


@pytest.mark.parametrize("name", list(REGISTRY))
def test_tuning(name: str) -> None:
    """Sampling is repeatable and produces distinct configurations."""
    a = variants(name, True, 3, 7)
    assert a == variants(name, True, 3, 7) and len(a) == 3 and a[1] != a[2]


@pytest.mark.parametrize("invalid", ["0s", "3x", "-1", 0, "nan"])
def test_invalid_budget(invalid: str | int) -> None:
    """Fail on nonsensical deadlines."""
    with pytest.raises(ValueError):
        parse_budget(invalid)


def test_limits() -> None:
    """Stop before a fold when time runs out and cap candidate count."""
    data = Dataset(load_iris(as_frame=True).frame)
    assert parse_budget("2m") == 120
    m = data.train(
        "target", "classification", trials=4, max_candidates=3, time_budget="60s"
    )
    assert m.run_info["budget"]["candidates_used"] == 3
    with pytest.raises(TimeoutError):
        data.train("target", "classification", time_budget="0.000001s")
    with pytest.raises(ValueError):
        data.train("target", "classification", n_jobs=0)
    with pytest.raises(ValueError):
        data.train("target", "regression", models=["nb"])
