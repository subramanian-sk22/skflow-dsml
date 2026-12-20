"""Quickstart, configuration, displays and explanation tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

import skflow_dsml as sk
from skflow_dsml.cli import main
from skflow_dsml.quickstart import config_values, infer


@pytest.mark.parametrize("mode", ["quick", "balanced", "thorough"])
@pytest.mark.parametrize("file_input", [False, True])
def test_train(mode: str, file_input: bool, tmp_path: Path) -> None:
    """Use every preset from both supported input types."""
    d = load_iris(as_frame=True).frame
    path = tmp_path / "iris.csv"
    d.to_csv(path, index=False)
    fitted = sk.train(
        path if file_input else d,
        "target",
        preset=mode,
        time_budget="60s",
        max_candidates=2,
    )
    assert fitted.cls and fitted.score > 0.8
    assert "SKFlow" in repr(fitted)
    assert (
        fitted.run_info["config"]["trials"]
        == {"quick": 1, "balanced": 2, "thorough": 3}[mode]
    )


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1, 2] * 15, "classification"),
        (["a", "b"] * 30, "classification"),
        ([0.4, 0.7] * 12, "regression"),
        (list(range(60)), "regression"),
        ([True, False] * 20, "classification"),
        ([0.0, 1.0] * 14, "classification"),
    ],
)
def test_infer(values: list, expected: str) -> None:
    """Infer task from common label types."""
    assert infer(pd.Series(values)) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "history: bad",
        "seed: [",
        "seed: 1\nseed: 2",
        "seed",
        "seed:",
        "seed: !object",
        "- not a mapping",
    ],
)
def test_config_errors(tmp_path: Path, bad: str) -> None:
    """Reject ambiguous or unsupported YAML without evaluation."""
    p = tmp_path / "x.yaml"
    p.write_text(bad)
    with pytest.raises(ValueError):
        config_values(p)


def test_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Map a flat configuration to CLI flags and check precedence."""
    monkeypatch.chdir(tmp_path)
    load_iris(as_frame=True).frame.to_csv("iris.csv", index=False)
    Path("cfg.yaml").write_text('# example\npreset: quick\nseed: 7\nmodels: ["linear"]')
    main(
        [
            "train",
            "iris.csv",
            "target",
            "--config",
            "cfg.yaml",
            "--seed",
            "8",
            "-o",
            "iris.skf",
        ]
    )
    with pytest.warns(UserWarning):
        model = sk.AutoML.load("iris.skf")
    assert model.model.run_info["config"]["seed"] == 8
    assert "SKFlow" in repr(model) and "unfitted" in repr(sk.AutoML())
    main(["init"])
    assert config_values("skflow.yaml")["preset"] == "balanced"


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_explanations(task: str, tmp_path: Path) -> None:
    """Verify held-out importance, per-row reasons and portable HTML."""
    d = load_iris(as_frame=True).frame
    d.columns = ["<script>", "b", "c", "d", "target"]
    d = d.sample(frac=1, random_state=42)
    target = "target" if task == "classification" else "b"
    m = sk.train(d.iloc[:-30], target, preset="quick", task=task)
    x = d[m.fields].iloc[-30:]
    y = d[target].iloc[-30:]
    imp = m.permutation_importance(x, y)
    pd.testing.assert_frame_equal(imp, m.permutation_importance(x, y))
    assert len(m.reasons(x)) == 30
    with pytest.raises(ValueError):
        m.permutation_importance(x, y.iloc[::-1])
    report = m.view()
    assert "Next steps" in repr(report)
    p = tmp_path / "a.html"
    m.report(p)
    assert report._repr_html_() == p.read_text()
    assert "<script>" not in p.read_text() and "<table>" in p.read_text()


@pytest.mark.parametrize("tty", [True, False])
@pytest.mark.parametrize("duration", ["60s", None])
def test_progress(
    tty: bool,
    duration: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No progress noise when stderr is redirected."""
    monkeypatch.setattr(sys.stderr, "isatty", lambda: tty)
    sk.train(
        load_iris(as_frame=True).frame,
        "target",
        preset="quick",
        progress=True,
        time_budget=duration,
        models=["linear"],
    )
    assert ("left" in capsys.readouterr().err) == tty


@pytest.mark.parametrize("bad", ["invalid", "missing", "unknown"])
def test_invalid_preset(bad: str) -> None:
    """A typo must produce an actionable list of alternatives."""
    with pytest.raises(ValueError, match="quick"):
        sk.train(pd.DataFrame(), "label", preset=bad)


@pytest.mark.parametrize("missing", ["absent", "bad_label", "id"])
def test_missing_column(missing: str) -> None:
    """Report the problematic target and row count."""
    with pytest.raises(ValueError, match=missing):
        sk.train(pd.DataFrame({"x": np.arange(30)}), missing)
