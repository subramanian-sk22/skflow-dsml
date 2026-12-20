"""Failures that should be explicit rather than silently changing the experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from demo import tickets
from skflow_dsml import AutoML, Study, check_batch
from skflow_dsml.diagnostics import audit_groups
from skflow_dsml.recipe import compile_graph
from skflow_dsml.search import leaderboard
from skflow_dsml.validation import check_split, group_codes


@pytest.mark.parametrize(
    "bad", [[], ["a", "b"], ["a", "b", "c", " "], ["a", "b", "c", None]]
)
def test_empty_groups(bad: list[str | None]) -> None:
    """Reject insufficient, empty and missing identifiers."""
    with pytest.raises(ValueError):
        group_codes(pd.Series(bad, dtype=object))


def test_leakage_guards() -> None:
    """Inject deliberate collisions into each split validation branch."""
    ids = np.arange(4)
    with pytest.raises(ValueError, match="overlapping"):
        check_split(ids[:2], ids[1:])
    with pytest.raises(ValueError, match="Group"):
        check_split(ids[:2], ids[2:], groups=ids % 2)
    with pytest.raises(ValueError, match="Chronological"):
        check_split(ids[:2], ids[2:], ticks=ids, gap=1)
    with pytest.raises(ValueError, match="leakage"):
        Study(
            tickets().assign(leak=tickets().resolved),
            "resolved",
            "classification",
            strict=True,
        )


def test_missing_values() -> None:
    """A numeric column and text can be entirely missing in training."""
    f = tickets(n=120).assign(note=None, age=np.nan).drop(columns="when")
    y = f.pop("resolved")
    model = AutoML(text="note", models=["linear"], max_candidates=1).fit(f, y)
    assert np.isfinite(model.predict_proba(f)).all().all()
    with pytest.raises(ValueError):
        model.predict(f.iloc[:0])
    with pytest.raises(ValueError):
        model.predict(f.assign(minutes=np.inf))
    with pytest.raises(ValueError):
        model.fit(f, y.astype(float).mask(y == 0))


def test_small_groups() -> None:
    """Suppress undersized groups and make omission visible."""
    result = audit_groups(
        pd.Series(["a", "b", None]), np.arange(3), np.arange(3), False, 2
    )
    assert (
        result["groups"] == [] and result["gap"] is None and result["omitted_rows"] == 3
    )


def test_regression_and_alignment() -> None:
    """No regression probabilities or implicit label realignment."""
    f = tickets(n=160)[["age", "minutes"]]
    m = AutoML("regression", max_candidates=1)
    with pytest.raises(RuntimeError):
        m.predict(f)
    with pytest.raises(ValueError):
        m.fit(f, f.minutes.iloc[::-1])
    m.fit(f[["age"]], f.minutes)
    with pytest.raises(TypeError):
        m.predict_proba(f[["age"]])
    assert np.isfinite(m.explain(f[["age"]]).change).all()


def test_invalid_settings() -> None:
    """Validate search, graph and norm contracts before work begins."""
    for opts in [
        dict(top_k=0),
        dict(cache_size=0),
        dict(seed=-1),
        dict(gap=1),
        dict(models=["bad"]),
        dict(min_group=1),
        dict(weights=[1]),
        dict(mask=1),
    ]:
        with pytest.raises(ValueError):
            Study(tickets(), "resolved", "classification", **opts)
    with pytest.raises(ValueError):
        leaderboard([], 0)
    with pytest.raises(ValueError):
        compile_graph({"join": ["other"]}, {"join": []})
    with pytest.raises(ValueError):
        check_batch([[np.nan]], [1])
    with pytest.raises(ValueError):
        check_batch([[1]], [1], max_norm=1)
