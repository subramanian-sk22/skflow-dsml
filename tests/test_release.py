"""Release-facing explanations, model cards and worker memory limits."""

import json
import sys
import threading
from pathlib import Path

import pytest
from sklearn.datasets import load_iris

import skflow_dsml as sk
from skflow_dsml import budget
from skflow_dsml.cli import main


def test_explain(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify card contents and CLI explanations from both supported formats."""
    d = load_iris(as_frame=True).frame
    m = sk.train(d, "target", policy="pilots")
    p = tmp_path / "demo.skf"
    q = tmp_path / "demo.json"
    m.save(p)
    m.report(q)
    card = json.loads(Path(str(p) + ".card.json").read_text())
    assert card["metrics"]["score"] == m.score
    assert card["versions"]["skflow"] == "1.0.0"
    assert m.selection in Path(str(p) + ".card.md").read_text()
    main(["explain-run", str(q)])
    text = capsys.readouterr().out
    assert "eliminated" in text and "untuned" in text
    with pytest.warns(UserWarning):
        main(["explain-run", str(p)])
    assert capsys.readouterr().out == text
    assert "Recommended next step" in repr(m.view())


@pytest.mark.parametrize("limit", [0, -1, float("inf")])
def test_limit(limit: float) -> None:
    with pytest.raises(ValueError, match="ceiling"):
        sk.train(load_iris(as_frame=True).frame, "target", memory_ceiling_mb=limit)


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX limit")
@pytest.mark.parametrize("models", [["linear"], ["linear", "tree", "extra"]])
def test_reject_ceiling(models: list[str]) -> None:
    with pytest.raises(ValueError, match="memory_ceiling_mb"):
        sk.train(
            load_iris(as_frame=True).frame,
            "target",
            models=models,
            max_candidates=len(models),
            trials=1,
            memory_ceiling_mb=1,
        )


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX limit")
def test_bounded_success() -> None:
    model = sk.train(
        load_iris(as_frame=True).frame,
        "target",
        models=["linear"],
        trials=1,
        memory_ceiling_mb=8192,
    )
    assert model.score > 0.8


def test_watch(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = threading.Event()

    def terminate(code: int) -> None:
        assert code == 74
        stop.set()

    monkeypatch.setattr(budget.os, "_exit", terminate)
    monkeypatch.setattr(budget, "peak_mb", lambda: 2.0)
    budget.watch(stop, 1)


@pytest.mark.parametrize(
    "platform,limit", [("linux", 8192), ("darwin", 1), ("darwin", 8192)]
)
def test_child_protocol(
    monkeypatch: pytest.MonkeyPatch, platform: str, limit: int
) -> None:
    """Exercise child-side branches with a simulated resource API."""
    import io
    import pickle
    import resource
    from unittest.mock import Mock

    d = load_iris(as_frame=True).frame
    study = sk.Study(d, "target", "classification")
    state = {k: v for k, v in vars(study).items() if k not in ("_cached", "_blocks")}
    state["worker_ceiling"] = limit
    req = io.BytesIO(pickle.dumps((state, "median/linear", 0)))
    output = io.BytesIO()
    setter = Mock()
    monkeypatch.setattr(resource, "getrlimit", lambda _: (resource.RLIM_INFINITY, -1))
    monkeypatch.setattr(resource, "setrlimit", setter)
    monkeypatch.setattr(resource, "RLIMIT_AS", 1, raising=False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(budget, "peak_mb", lambda: 150.0)
    budget.serve(req, output)
    output.seek(0)
    message = pickle.load(output)
    if limit == 1:
        assert isinstance(message, MemoryError)
    else:
        assert len(message) == 3
    if platform == "linux":
        setter.assert_called_once_with(1, (8192 * 2**20, -1))


def test_legacy_recipe(tmp_path: Path) -> None:
    """Replay a pre-augmentation configuration with the legacy data contract."""
    d = load_iris(as_frame=True).frame
    m = sk.train(d, "target", preset="quick", models=["linear"], train_mask=0)
    out = tmp_path / "recipe.json"
    m.report(out)
    doc = json.loads(out.read_text())
    doc["run"]["environment"]["skflow"] = "0.6.0"
    doc["run"]["config"].pop("train_mask")
    out.write_text(json.dumps(doc))
    restored = sk.refit(sk.Dataset(d), out)
    assert restored.score == pytest.approx(m.score)
    doc["run"]["budget"]["refit_count"] = 0
    out.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Partial fit"):
        sk.refit(sk.Dataset(d), out)


def test_undersized_folds() -> None:
    """A candidate with too few neighbors is ineligible."""
    d = load_iris(as_frame=True).frame
    s = sk.Study(d, "target", "classification", models=["knn"], train_mask=0)
    s.folds[0] = (s.folds[0][0][:2], s.folds[0][1])
    assert s.fit_candidate("median/knn", 0) is None


def test_broken_worker() -> None:
    """A dead child must never silently fall back to an unbounded fit."""
    study = sk.Study(load_iris(as_frame=True).frame, "target", "classification")
    w = budget.Worker()
    w.proc.kill()
    w.proc.wait()
    try:
        with pytest.raises(MemoryError):
            w.run(study, "median/linear", 0)
    finally:
        w.close()
