"""Persist trusted weights, refuse corrupt files and exercise the CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skflow_dsml import AutoML
from skflow_dsml.cli import main


@pytest.mark.parametrize(
    "cmd", ["doctor", "init", "train", "predict", "report", "compare"]
)
def test_help(cmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Every help screen provides a working example."""
    with pytest.raises(SystemExit) as result:
        main([cmd, "--help"])
    assert result.value.code == 0 and "Example:" in capsys.readouterr().out


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_saved(tmp_path: Path, task: str) -> None:
    """Check prediction parity and metadata before and after a round trip."""
    x = pd.DataFrame({"x": range(60)})
    a = AutoML(task, models=["linear"]).fit(
        x, x.x % 2 if task == "classification" else x.x * 3
    )
    path = tmp_path / "model.skf"
    a.save(path)
    with pytest.warns(UserWarning, match="trusted"):
        b = AutoML.load(path)
    np.testing.assert_array_equal(a.predict(x), b.predict(x))
    raw = path.read_bytes()
    _, head, data = raw.split(b"\n", 2)
    for key, value in [
        ("skflow", "old"),
        ("sklearn", "old"),
        ("schema", {}),
        ("schema", {"fields": ["wrong"]}),
    ]:
        header = json.dumps({**json.loads(head), key: value}).encode() + b"\n" + data
        path.write_bytes(hashlib.sha256(header).hexdigest().encode() + b"\n" + header)
        with (
            pytest.warns(UserWarning),
            pytest.raises(ValueError, match="mismatch|schema"),
        ):
            AutoML.load(path)
    path.write_bytes(raw[:-1])
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="Checksum"):
        AutoML.load(path)


def test_no_training_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use model weights in a directory with no training data."""
    monkeypatch.chdir(tmp_path)
    main(["doctor"])
    main(["init"])
    assert json.loads(Path("skflow.yaml").read_text())["seed"] == 42
    x = pd.DataFrame({"feature": range(60)})
    x.assign(label=x.feature % 2).to_csv("data.csv", index=False)
    main(["train", "data.csv", "label", "classification", "-o", "run.skf"])
    Path("data.csv").unlink()
    x.to_csv("batch.csv", index=False)
    with pytest.warns(UserWarning):
        main(["predict", "run.skf", "batch.csv", "-o", "out.csv"])
        main(["report", "run.skf", "-o", "out.md"])
    assert len(pd.read_csv("out.csv")) == 60
    with pytest.raises(SystemExit):
        main(["train", "data.csv", "label", "classification", "-o", "data.csv"])


@pytest.mark.parametrize(
    "family",
    [
        "linear",
        "forest",
        "extra",
        "hist",
        "boost",
        "svm_linear",
        "svm_rbf",
        "knn",
        "sgd",
        "ridge",
        "nb",
        "tree",
    ],
)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_registry_roundtrip(tmp_path: Path, family: str, task: str) -> None:
    """Every supported fitted family must survive serialization independently."""
    from sklearn.datasets import load_iris

    from skflow_dsml import Study

    if family == "nb" and task == "regression":
        with pytest.raises(ValueError):
            Study(load_iris(as_frame=True).frame, "target", task, models=[family]).run()
        return
    frame = load_iris(as_frame=True).frame
    f = Study(
        frame,
        "target" if task == "classification" else frame.columns[0],
        task,
        models=[family],
    )
    m = f.run()
    key = f.plan().iloc[0].pipeline
    m.pipeline = f.fit_candidate(key)
    path = tmp_path / "fit.skf"
    m.save(path)
    with pytest.warns(UserWarning):
        loaded = AutoML.load(path)
    np.testing.assert_array_equal(m.predict(f.b), loaded.predict(f.b))


def test_unknown_component(tmp_path: Path) -> None:
    """Reject unknown objects even with an intact file checksum."""
    x = pd.DataFrame({"x": range(40)})
    m = AutoML(models=["linear"]).fit(x, x.x % 2)
    m.model.run_info["custom"] = Path("example")
    m.save(tmp_path / "bad.skf")
    with (
        pytest.warns(UserWarning),
        pytest.raises(ValueError, match="Unsupported model"),
    ):
        AutoML.load(tmp_path / "bad.skf")
