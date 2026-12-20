"""Acceptance tests matching the fourteen requested project outcomes."""

from __future__ import annotations

import json
import re
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from demo import tickets
from skflow_dsml import AutoML, Dataset, Study, check_batch, fingerprint, refit
from skflow_dsml.reporting import markdown
from skflow_dsml.search import leaderboard


@pytest.fixture(scope="module")
def flow() -> Study:
    """Use an expanding window with a gap and one protected audit column."""
    return Dataset(tickets(n=240)).workflow(
        "resolved",
        "classification",
        text="note",
        time_col="when",
        gap=2,
        audit="region",
        max_candidates=6,
        top_k=2,
        policy="legacy",
    )


def test_01_workflow(flow: Study) -> None:
    """Planning, comparison, selection and inference share one study."""
    assert not flow.plan().empty
    ranked = flow.compare()
    fits = flow.fit_count
    model = flow.run()
    assert model.selection == ranked.iloc[0].pipeline
    assert flow.run() is model and flow.fit_count == fits + 1


def test_02_ranking(flow: Study) -> None:
    """Recompute the board from component weights and check tie handling."""
    m = flow.run()
    board = m.run_info["leaderboard"]
    assert len(board) == 2
    for r in board:
        assert r["folds"] == 3 and sum(r["components"]) == pytest.approx(r["utility"])
    assert board[0]["utility"] >= board[1]["utility"]
    assert (
        leaderboard([dict(pipeline=k, utility=1) for k in "cba"], 2)[0]["pipeline"]
        == "a"
    )
    assert {key.split("/")[1] for key in flow.plan().pipeline} == {"linear", "forest"}


def test_03_sparse_time(flow: Study) -> None:
    """Check true CSR output and strict chronology including a two-tick embargo."""
    for left, right in [(flow.train_idx, flow.test_idx)] + [
        (flow.train_idx[a], flow.train_idx[b]) for a, b in flow.folds
    ]:
        assert left.max() + 2 < right.min()
    m = flow.run()
    assert issparse(m.pipeline[:-1].transform(flow.b))
    assert m.run_info["scheme"] == "expanding window"


def test_04_core() -> None:
    """Inspect installed metadata and prohibit heavy imports."""
    deps = metadata.requires("skflow-dsml") or []
    names = {re.split(r"[<>= ;]", d)[0] for d in deps if "extra ==" not in d}
    assert names == {"numpy", "scipy", "pandas", "scikit-learn"}
    assert not {"torch", "tensorflow", "matplotlib"} & set(sys.modules)


def test_05_budget(flow: Study) -> None:
    """Six candidates become three then two. No repeated earlier folds."""
    b = flow.run().run_info["budget"]
    assert b["cv_fits_used"] == 3 + 6 + 3 + 2 < b["cv_fits_allowed"]
    assert b["candidates_used"] == 6 and b["cache_hits"] > 0
    assert flow.fit_count == 15
    assert any(r["decision"] == "candidate cap" for r in flow.ranking)


def test_06_group_isolation() -> None:
    """All three inner folds and the final split must isolate IDs."""
    frame = tickets(n=360).assign(person=np.arange(360) // 6)
    study = Study(frame, "resolved", "classification", group="person", exclude=["when"])
    for a, b in [(study.train_idx, study.test_idx)] + [
        (study.train_idx[i], study.train_idx[j]) for i, j in study.folds
    ]:
        assert set(frame.person.iloc[a]).isdisjoint(frame.person.iloc[b])
    assert "person" not in study.a


def test_07_provenance(flow: Study) -> None:
    """Fingerprint is chunk invariant and sensitive to data and ordering."""
    x = tickets(n=240)
    assert fingerprint(x, 1) == fingerprint(x, 33) == flow.digest
    assert fingerprint(x.iloc[::-1]) != flow.digest
    x.loc[0, "note"] = "changed"
    assert fingerprint(x) != flow.digest
    run = flow.run().run_info
    assert run["config"]["seed"] == 42 and "scipy" in run["environment"]["packages"]


def test_08_dag(flow: Study, tmp_path: Path) -> None:
    """Rebuild winner, verify prediction parity, then reject a cycle."""
    model = flow.run()
    path = tmp_path / "recipe.json"
    model.report(path)
    data = Dataset(tickets(n=240))
    copy = refit(data, path)
    pd.testing.assert_frame_equal(
        copy.predict_proba(flow.b), model.predict_proba(flow.b)
    )
    doc = json.loads(path.read_text())
    doc["run"]["graph"]["num"] = ["join"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Cyclic"):
        refit(data, path)


def test_09_domain() -> None:
    """Training and inference both enforce nonempty and allowed fields."""
    data = Dataset(tickets(n=160))
    opts = dict(
        target="resolved",
        task="classification",
        exclude=["when"],
        text="note",
        required=["channel"],
        allowed={"channel": ["app", "email"]},
        ranges={"age": [18, 90]},
        max_candidates=1,
    )
    m = data.train(**opts)
    row = data.frame[m.fields].iloc[[0]]
    for value in ("sms", None, " "):
        with pytest.raises(ValueError):
            m.predict(row.assign(channel=value))
    data.frame.loc[0, "channel"] = "sms"
    with pytest.raises(ValueError):
        data.train(**opts)


def test_10_audit(flow: Study) -> None:
    """Independently recompute each group error and check sensitivity."""
    m = flow.run()
    assert "region" not in m.fields
    pred = m.predict(flow.b)
    rows = m.run_info["audit"]["groups"]
    assert len(rows) == 2
    for row in rows:
        mask = flow.audit_values == row["group"]
        assert row["error"] == pytest.approx((pred[mask] != flow.v[mask]).mean())
    assert set(m.explain(flow.b).feature) == set(m.fields)


def test_11_reports(flow: Study) -> None:
    """Report includes all sections and the current experiment."""
    doc = flow.run().summary()
    rendered = markdown(doc)
    for part in [
        "SHA-256",
        "Resource plan",
        "Group error",
        "Experiment history",
        "Ranked finalists",
        "Feature sensitivity",
        "split leakage check: PASS",
    ]:
        assert part in rendered
    assert doc["run"]["history"][-1]["holdout"] == doc["diagnosis"]["holdout"]


def test_12_batch() -> None:
    """Detect vanishing, missing and exploding gradients and bad examples."""
    x = np.ones((3, 2))
    assert check_batch(x, x, shape=(2,), gradients=[[3], [4]])["gradient_norm"] == 5
    for grads in ([], [[0]], [[np.inf]], [[6]]):
        with pytest.raises(ValueError):
            check_batch(x, x, gradients=grads, min_norm=0.01, max_norm=5)
    with pytest.raises(ValueError):
        check_batch(x, x[:2])


def test_13_pinned_core() -> None:
    """The running scientific stack matches a declared version pin per package."""
    pins = Path("constraints.txt").read_text().splitlines()
    for name in ["numpy", "scipy", "pandas", "scikit-learn"]:
        assert any(
            pin.split(" ;")[0] == f"{name}=={metadata.version(name)}" for pin in pins
        )


@pytest.mark.parametrize("name", ["linear", "forest"])
def test_14_shared_api(name: str) -> None:
    """Two independent families obey the same indexed API."""
    x = tickets(n=200).drop(columns="when")
    y = x.pop("resolved")
    automl = AutoML(models=[name], text="note", max_candidates=1).fit(x, y)
    assert automl.model.winner == name
    pred = automl.predict(x)
    prob = automl.predict_proba(x)
    assert pred.index.equals(x.index)
    np.testing.assert_allclose(prob.sum(axis=1), 1)
    np.testing.assert_array_equal(prob.idxmax(axis=1), pred)
    assert len(automl.explain(x)) == len(x.columns)
