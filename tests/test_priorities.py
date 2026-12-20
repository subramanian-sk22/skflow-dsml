"""User-facing data profiles, search modes and adaptive validation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

import skflow_dsml as sk
from skflow_dsml.cli import main
from skflow_dsml.racing import race
from skflow_dsml.reporting import markdown


def test_explain_score():
    f = pd.DataFrame(
        {"x": [1, 1, 2, np.inf], "constant": [0] * 4, "y": [1, 1, 0, None]}
    )
    original = f.copy()
    a = sk.analyze(f, "y")
    assert a.quality_factors == dict(
        usable_cells=10 / 12, unique_rows=0.75, varying_features=0.5
    )
    assert a.quality_score == 31.25
    assert a.infinite["x"] == a.missing["y"] == a.duplicates == 1
    assert "31.25/100" in a.summary()
    assert json.loads(str(a)) == a.to_dict()
    pd.testing.assert_frame_equal(f, original)


def test_warnings():
    f = pd.DataFrame(
        {"label": [0] * 19 + [1], "copy": [0] * 19 + [1], "z": [None] * 20}
    )
    a = sk.analyze(f, "label")
    assert a.minority_fraction == 0.05 and a.target_copies == ["copy"]
    assert a.constants == ["z"] and a.suggested_models[0] == "hist"
    assert "leakage" in a.summary()
    assert sk.analyze(f, text="z").suggested_models == ["linear", "svm_rbf"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "unknown"},
        {"target": "unknown"},
        {"target": "a", "text": "a"},
        {"target": "a"},
        {"text": "b"},
    ],
)
def test_invalid_profile(kwargs):
    with pytest.raises(ValueError):
        sk.analyze(pd.DataFrame({"a": [1]}), **kwargs)


@pytest.mark.parametrize("data", ["a,a\\n1,2", "a,\\n1,2", "a,b\\n", ""])
def test_invalid_csv(tmp_path, data):
    p = tmp_path / "data.csv"
    p.write_text(data)
    with pytest.raises(ValueError):
        sk.analyze(p)


def test_suggestion_without_fit(monkeypatch):
    f = load_iris(as_frame=True).frame.rename(columns={"target": "self"})

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected training")

    monkeypatch.setattr(sk.Study, "fit_candidate", forbidden)
    a = sk.train(f, "self", mode="suggestion", models=["linear"])
    assert a.rows == 120 and a.suggested_models == ["linear"]
    assert a.candidates == ["median/linear", "median/linear@1"]
    assert not sk.train(f, "self", mode="suggestion", ram_mb=0.001).candidates


@pytest.mark.parametrize(
    "options",
    [{"mode": "manual"}, {"mode": "invalid"}, {"mode": "manual", "models": []}],
)
def test_invalid_modes(options):
    with pytest.raises(ValueError, match="mode"):
        sk.train(load_iris(as_frame=True).frame, "target", **options)


def test_manual_report():
    f = load_iris(as_frame=True).frame
    m = sk.train(f, "target", mode="manual", models=["linear"])
    info = m.run_info
    assert info["mode"] == "manual" and info["config"]["policy"] == "exhaustive"
    assert info["analysis"]["candidates"] == ["median/linear"]
    assert info["analysis"]["rows"] == info["development"]
    assert "Development data quality" in markdown(m.summary())


def test_adaptive_search():
    f = load_iris(as_frame=True).frame
    m = sk.train(f, "target", policy="adaptive", seed=42)
    full = sk.train(f, "target", policy="exhaustive", seed=42)
    assert m.run_info["mode"] == "automatic"
    assert (
        m.run_info["analysis"]
        == sk.train(f, "target", mode="suggestion", seed=42).to_dict()
    )
    assert (
        m.run_info["budget"]["cv_fits_used"] < full.run_info["budget"]["cv_fits_used"]
    )
    assert m.selection == full.selection


@pytest.mark.parametrize("cls", [True, False])
def test_adaptive_ties_and_protection(cls):
    keys = ["median/linear", "a", "b", "c", "d", "e"]
    scores = dict(zip(keys, [0.12, 0, 0.01, 0.01, 0.07, 0.08]))

    def evaluate(key, fold):
        return {"cv": 1 - scores[key] if cls else 1 + scores[key]}

    kept, events = race(keys, evaluate, cls, False, adaptive=True)
    assert kept == keys[:4]
    assert len(events) == 10


def test_cli_modes(tmp_path: Path, capsys):
    p = tmp_path / "iris.csv"
    load_iris(as_frame=True).frame.to_csv(p, index=False)
    main(["analyze", str(p), "target"])
    assert json.loads(capsys.readouterr().out)["rows"] == 150
    config = tmp_path / "settings.json"
    config.write_text('{"mode":"suggestion","models":["linear"]}')
    out = tmp_path / "plan.json"
    cmd = ["train", str(p), "target", "--config", str(config), "-o", str(out)]
    main(cmd)
    assert json.loads(out.read_text())["rows"] == 120
    with pytest.raises(SystemExit):
        main(cmd + ["--save", str(tmp_path / "bad.skf")])
    assert not (tmp_path / "bad.skf").exists()
    main(cmd + ["--mode", "manual", "--policy", "adaptive"])
    assert json.loads(out.read_text())["run"]["mode"] == "manual"


@pytest.mark.parametrize("cls", [True, False])
def test_adaptive_keeps_close_scores_below_median(cls):
    scores = {"first": 0, "second": 0.01, "third": 0.03, "last": 0.09}

    def evaluate(key, fold):
        return {"cv": 1 - scores[key] if cls else 10 * (1 + scores[key])}

    kept, _ = race(list(scores), evaluate, cls, False, adaptive=True)
    assert kept == ["first", "second", "third"]


def test_holdout_does_not_influence_quality():
    f = load_iris(as_frame=True).frame
    study = sk.Dataset(f).workflow("target", "classification", seed=42)
    before = sk.train(f, "target", mode="suggestion", seed=42)
    f.iloc[study.test_idx, 0] = np.nan
    assert sk.analyze(f, "target").quality_score < 100
    assert sk.train(f, "target", mode="suggestion", seed=42) == before


def test_adaptive_benchmark_report(tmp_path, capsys):
    from benchmarks.run import path, summarize

    for mode in ["adaptive", "full"]:
        runs = [
            dict(
                seed=seed,
                fold=fold,
                score=0.8,
                seconds=0.5,
                key="a" if mode == "full" or fold else "b",
                fits=2 if mode == "adaptive" else 3,
                allowed=3,
            )
            for seed in range(42, 47)
            for fold in range(2)
        ]
        path(tmp_path, "Wine", mode).write_text(
            json.dumps(
                dict(mode=mode, name="Wine", cls=True, rows=178, peak=20, runs=runs)
            )
        )
    assert summarize(tmp_path, ["Wine"], ["adaptive", "full"], None, None) == 0
    output = capsys.readouterr().out
    assert "agreement 5/10" in output and "saved 33.33%" in output
