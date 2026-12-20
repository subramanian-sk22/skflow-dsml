"""Row budgets, deadline interruption and worker fault recovery."""

import io
import pickle
import time

import numpy as np
import pytest
from sklearn.datasets import load_iris

from skflow_dsml import Study, train
from skflow_dsml.budget import Worker, serve, subset


@pytest.mark.parametrize("cls", [True, False])
def test_nested(cls: bool) -> None:
    d = load_iris(as_frame=True).frame
    a, b = [subset(np.arange(150), d.target, cls, f, 9) for f in (0.2, 0.5)]
    assert len(a) == 30 and len(b) == 75 and set(a) <= set(b)


def test_pilots() -> None:
    m = train(load_iris(as_frame=True).frame, "target", policy="pilots")
    b = m.run_info["budget"]
    assert b["cv_fits_used"] < b["cv_fits_allowed"]
    assert len(b["pilot_estimates"]) == 7
    assert {e.get("fraction") for e in m.run_info["events"]} == {None, 0.2, 0.5}


def test_worker_deadline() -> None:
    f = Study(load_iris(as_frame=True).frame, "target", "classification")
    worker = Worker()
    f.deadline = time.perf_counter() + 0.001
    try:
        with pytest.raises(TimeoutError):
            worker.run(f, "median/linear", 0)
    finally:
        worker.close()
    assert worker.proc.poll() is not None


def test_local_worker() -> None:
    f = Study(load_iris(as_frame=True).frame, "target", "classification")
    state = {k: v for k, v in vars(f).items() if k not in ("_cached", "_blocks")}
    source = io.BytesIO(
        pickle.dumps((state, "median/linear", 0))
        + pickle.dumps((state, "median/nb", 0))
    )
    out = io.BytesIO()
    serve(source, out)
    out.seek(0)
    assert pickle.load(out)[0].predict(f.b).size == len(f.b)


def test_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    f = Study(
        load_iris(as_frame=True).frame, "target", "classification", time_budget=20
    )
    original = f.fit_candidate

    def end(key: str, fold: int = -1):
        model = original(key, fold)
        f.deadline = time.perf_counter() - 1
        return model

    monkeypatch.setattr(f, "fit_candidate", end)
    m = f.run()
    assert m.run_info["budget"]["refit_count"] == 0
    assert f.worker is None and m.score > 0.6 and f.partial
    assert m.summary()["diagnosis"]["warnings"]


def test_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    f = Study(load_iris(as_frame=True).frame, "target", "classification")
    with pytest.raises(TimeoutError):
        f._recover()

    def explode(key: str, fold: int = -1) -> None:
        raise TimeoutError

    monkeypatch.setattr(f, "fit_candidate", explode)
    assert f.evaluate("median/linear", 1) is None
    with pytest.raises(ValueError):
        f._screen(["a", "b", "c"])
    f.deadline = time.perf_counter() - 1
    with pytest.raises(TimeoutError):
        f._screen(["a", "b", "c"])


def test_warm_forest() -> None:
    """Growing on one training partition preserves predictions across thread counts."""
    from sklearn.datasets import load_digits

    df = load_digits(as_frame=True).frame.iloc[:750]
    outputs = []
    for jobs in (1, 2):
        study = Study(df, "target", "classification", n_jobs=jobs, models=["forest"])
        model = study.fit_candidate("median/forest")
        assert len(model[-1].estimators_) == 40
        outputs.append(model.predict_proba(study.b))
    np.testing.assert_array_equal(*outputs)


def test_memory_and_time_skips(monkeypatch: pytest.MonkeyPatch) -> None:
    study = Study(load_iris(as_frame=True).frame, "target", "classification", ram_mb=1)

    def no_fit(key: str, fold: int = -1) -> None:
        raise MemoryError

    monkeypatch.setattr(study, "fit_candidate", no_fit)
    assert study.evaluate("abc", 1) is None
    study.deadline = time.perf_counter() - 1
    assert study.evaluate("xyz", 1) is None
    study.deadline = None
    monkeypatch.setattr(study, "fit_candidate", lambda *args: None)
    with pytest.raises(ValueError):
        study._screen(["a", "b", "c"])
    study._estimates = dict.fromkeys("abc", 5.0)
    monkeypatch.setattr(study, "fit_candidate", lambda *args: object())
    with pytest.raises(ValueError):
        study._screen(["a", "b", "c"])


def test_recovery_after_fold() -> None:
    study = Study(load_iris(as_frame=True).frame, "target", "classification")
    key = "median/linear"
    study.backups[key] = study.fit_candidate(key, 0)
    study._scores[key] = [[0.8, 0.7, 0.6]]
    study._recover()
    assert study.board[0]["cv"] == 0.7
