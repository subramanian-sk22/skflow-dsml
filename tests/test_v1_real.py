"""Public v1 contracts exercised with observed datasets and local WAV recordings."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_digits, load_iris, load_wine
from sklearn.model_selection import train_test_split

import skflow_dsml as sk
from skflow_dsml.cli import main

CACHE = Path(__file__).resolve().parents[1] / "benchmarks" / "cache"


@pytest.fixture
def iris():
    return load_iris(as_frame=True).frame


@pytest.fixture
def csv(tmp_path, iris):
    p = tmp_path / "iris.csv"
    iris.to_csv(p, index=False)
    return p


@pytest.fixture
def model(iris):
    return sk.train(iris, "target", mode="manual", models=["linear"], engineer=True)


@pytest.mark.parametrize("loader", [load_iris, load_diabetes, load_wine, load_digits])
def test_profile(loader):
    f = loader(as_frame=True).frame
    a = sk.analiyes(f, "target")
    assert a == sk.analyse(f, "target")
    assert a.readiness()["quality"] == a.quality_score
    assert a.solutions() and a.problems()["duplicates"] == f.duplicated().sum()
    assert sk.clean(f, target="target")["report"] == a.to_dict()
    assert sk.find(f, "target").task == a.task
    assert not any(r["flagged"] for r in sk.drift_check(f, f).values())


@pytest.mark.parametrize(
    "goal", ["speed", "accuracy", "balanced", "low_power", "low_memory"]
)
def test_goals(iris, goal):
    plan = sk.find(iris, "target", resources="auto", optimization=goal)
    assert plan.candidates
    if goal.startswith("low"):
        assert len(plan.candidates) == 1


def test_auto_memory(tmp_path, iris):
    db = tmp_path / "runs.db"
    assert not sk.experiments(db)
    sk.train(iris, "target", memory=db, preset="quick")
    b = sk.train(load_wine(as_frame=True).frame, "target", memory=db, preset="quick")
    assert len(sk.experiments(db)) == 2
    assert max(r["history_vote"] for r in b.run_info["plan"]) > 0
    assert sk.hardware()["cpus"] > 0
    with pytest.raises(ValueError):
        sk.train(iris, "target", memory=db, ram_mb=0.00001)
    assert sk.experiments(db)[-1]["error"] == "ValueError"


@pytest.mark.parametrize(
    "kwargs", [{"resources": "invalid"}, {"optimization": "other"}]
)
def test_resources_error(iris, kwargs):
    with pytest.raises(ValueError):
        sk.train(iris, "target", **kwargs)


def test_leakage(iris):
    # The dataset's original species labels are also available as names.
    d = iris.assign(species=load_iris().target_names[iris.target], label=iris.target)
    r = sk.leakage_check(d, "target")
    assert r["copies"] == ["label"] and r["proxies"] == ["species"]
    assert r["review"]
    assert sk.leakage_check(iris, "target", threshold=0.8)["correlations"]
    with pytest.raises(ValueError):
        sk.leakage_check(d, "target", threshold=0)


def test_missing_data():
    p = CACHE / "Titanic.csv"
    if not p.exists():
        pytest.skip("Titanic cache unavailable")
    f = pd.read_csv(p)
    assert sk.clean(f, target="target")["report"]["missing"]["x2"]
    result = sk.clean(f, target="target", apply=True, deduplicate=True)
    assert not result.duplicated().any()
    assert sk.engineer(f, target="target").target.equals(f.target)
    assert "x1__length" in sk.engineer(f, target="target")
    assert sk.train(f, "target", preset="quick").run_info["effective_train_mask"] == 0
    drift = sk.drift_check(f.iloc[:100], f.iloc[-100:])
    assert any(v["flagged"] for v in drift.values())


def test_tuning(iris, model):
    assert sk.overfitting_check(model)["gap"] is not None
    tuned = model.improve(iris, max_attempts=5)
    result = tuned.run_info["improvement"]
    assert result["selected_cv"] >= result["previous_cv"]
    assert len(result["attempts"]) == 5
    with pytest.raises(ValueError):
        model.improve(iris.iloc[::-1])
    with pytest.raises(ValueError):
        model.improve(iris, max_attempts=0)


@pytest.mark.parametrize("loader", [load_iris, load_diabetes])
def test_prediction(loader):
    d = loader(as_frame=True).frame
    a, b = train_test_split(d, test_size=0.3, random_state=43)
    x = b.drop(columns="target").head()
    m = sk.train(a, "target", models=["linear"], mode="manual")
    second = sk.train(a, "target", models=["forest"], mode="manual")
    assert sk.ensemble([m, second], x, weights=[1, 0]).tolist() == pytest.approx(
        m.predict(x).tolist()
    )
    pred = m.confidence(x, b)
    if m.cls:
        np.testing.assert_allclose(pred.sum(axis=1), 1)
    else:
        assert (pred.lower <= pred.prediction).all() and (
            pred.upper >= pred.prediction
        ).all()
    with pytest.raises(ValueError):
        m.confidence(x, a)
    with pytest.raises(ValueError):
        sk.ensemble([m, second], x, weights=[0, 0])
    online = sk.incremental(a, "target")
    online.update(b)
    assert online.seen == len(d) and len(online.predict(x)) == len(x)
    with pytest.raises(ValueError):
        online.predict(b)


def test_forecast():
    path = CACHE / "additional" / "Stocks.csv"
    if not path.exists():
        pytest.skip("Local stocks history unavailable")
    df = pd.read_csv(path)
    result = sk.forecast(df, "target", lags=5, horizon=3, models=["linear"])
    assert result.step.tolist() == [1, 2, 3]
    assert np.isfinite(result.prediction).all() and (result.backtest_mae >= 0).all()
    with pytest.raises(ValueError):
        sk.forecast(df, "target", lags=0)


def test_images():
    d = load_digits()
    m = sk.train_media(d.images[:300], d.target[:300], kind="image", preset="quick")
    x = sk.image_features(d.images[300:305])
    assert len(m.predict(x)) == 5
    with pytest.raises(ValueError):
        sk.image_features(d.target)
    with pytest.raises(ValueError):
        sk.train_media(d.images, d.target, kind="video")


def test_local_audio(tmp_path):
    from scipy.io import wavfile

    sounds = sorted(Path("/System/Library/Sounds").glob("*.aiff"))
    if not shutil.which("afconvert") or len(sounds) < 3:
        pytest.skip("Local sound files and converter required")
    paths = []
    labels = []
    for sound in sounds[:3]:
        dest = tmp_path / (sound.stem + ".wav")
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16", sound, dest], check=True
        )
        rate, x = wavfile.read(dest)
        for i, chunk in enumerate(np.array_split(x, 10)):
            p = tmp_path / f"{sound.stem}{i}.wav"
            wavfile.write(p, rate, chunk)
            labels.append(sound.stem)
            paths.append(p)
    m = sk.train_media(paths, labels, kind="audio", preset="quick")
    assert len(m.predict(sk.audio_features(paths[:2]))) == 2


def test_portable(tmp_path, csv):
    m = sk.train(csv, "target", engineer=True, mode="manual", models=["linear"])
    x = pd.read_csv(csv).drop(columns="target").head()
    x.to_csv(tmp_path / "x.csv", index=False)
    script = m.export_code(tmp_path / "pipeline.py")
    subprocess.run(
        [sys.executable, "-I", script, csv, "x.csv", "y.csv"], cwd=tmp_path, check=True
    )
    assert pd.read_csv(tmp_path / "y.csv").prediction.tolist() == m.predict(x).tolist()
    assert "Filter pipelines" in m.dashboard(tmp_path / "view.html").read_text()
    with pytest.raises(ValueError):
        m.dashboard(tmp_path / "view.md")
    with pytest.raises(ValueError):
        m.export_code(tmp_path / "view.txt")


@pytest.mark.parametrize("action", ["find", "analyze", "leakage_check", "clean"])
def test_cli_profile(csv, action, capsys):
    main([action, str(csv), "target"])
    assert json.loads(capsys.readouterr().out)


def test_cli_drift(csv, capsys):
    main(["drift_check", str(csv), str(csv)])
    assert not json.loads(capsys.readouterr().out)["target"]["flagged"]


def test_cli_model(csv, tmp_path):
    p = str(tmp_path / "model.skf")
    main(
        ["train", str(csv), "target", "--engineer", "--optimization", "speed", "-o", p]
    )
    for action, dest in [
        ("dashboard", "view.html"),
        ("export_code", "code.py"),
        ("improve_model", "new.skf"),
    ]:
        out = tmp_path / dest
        args = [str(csv)] if action == "improve_model" else []
        with pytest.warns(UserWarning):
            main([action, p, *args, "-o", str(out)])
        assert out.exists()


@pytest.mark.parametrize("name", ["analiyes", "analyse", "Analyze"])
def test_actions(name, iris):
    a = sk.run(name, iris, "target")
    assert sk.run("quality score", iris, "target") == a.quality_score
    assert sk.run("leakage-check", iris, "target") == sk.leakage_check(iris, "target")


def test_actions_model(iris, model):
    assert sk.run("diagnose", model) == model.diagnose()
    assert sk.run("improve model", model, iris, max_attempts=1).run_info["improvement"]
    with pytest.raises(ValueError):
        sk.run("__import__", "os")


def test_calendar():
    p = (
        Path(sys.base_prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/matplotlib/mpl-data/sample_data/msft.csv"
    )
    if not p.exists():
        pytest.skip("Local historical OHLC data unavailable")
    d = pd.read_csv(p).head(80)
    d["Date"] = pd.to_datetime(d.Date, format="%d-%b-%y")
    x = sk.engineer(d, target="Close", dates=("Date",))
    assert x.Date__month.equals(d.Date.dt.month)
    a = sk.forecast(d, "Close", time_col="Date", models=["linear"])
    b = sk.forecast(d.iloc[::-1], "Close", time_col="Date", models=["linear"])
    pd.testing.assert_frame_equal(a, b)


def test_errors(iris, model):
    with pytest.raises(ValueError):
        sk.clean(iris, deduplicate=True)
    with pytest.raises(ValueError):
        sk.engineer(iris, target="absent")
    with pytest.raises(ValueError):
        sk.engineer(iris, target="target", dates=("target",))
    with pytest.raises(ValueError):
        sk.engineer(sk.engineer(iris))
    with pytest.raises(ValueError):
        sk.drift_check(iris, iris.drop(columns="target"))
    with pytest.raises(ValueError):
        sk.ensemble([model], iris)
    with pytest.raises(ValueError):
        sk.audio_features([])
    with pytest.raises(ValueError):
        sk.incremental(iris, "target", task="invalid")


def test_memory_conflict(csv):
    with pytest.raises(ValueError):
        sk.train(csv, "target", memory=csv)


def test_cli_forecast(capsys):
    path = CACHE / "additional" / "Stocks.csv"
    if not path.exists():
        pytest.skip("Stock cache unavailable")
    main(["forecast", str(path), "target"])
    assert json.loads(capsys.readouterr().out)[0]["step"] == 1


def test_media_bounds():
    data = load_digits().images[:2]
    rgb = np.repeat(data[..., None], 3, axis=-1)
    np.testing.assert_allclose(
        sk.image_features(data), sk.image_features(rgb), atol=1e-12
    )
    with pytest.raises(ValueError):
        sk.image_features(load_digits().images.reshape(1, -1, 8))


def test_cli_memory(csv, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(
            [
                "train",
                str(csv),
                "target",
                "--memory",
                str(csv),
                "-o",
                str(tmp_path / "m.json"),
            ]
        )
    assert "SQLite" in capsys.readouterr().err


def test_independent_calibration(iris, model):
    x = iris[model.fields].head()
    with pytest.raises(ValueError):
        model.confidence(x, iris.head())
    with pytest.raises(ValueError):
        model.confidence(x, iris.head(25))


def test_numeric_confirmation():
    f = load_diabetes(as_frame=True).frame
    m = sk.train(f.iloc[:-20], "target", preset="quick")
    with pytest.raises(ValueError):
        m.confidence(f[m.fields].head(), f.tail(20), coverage=0.99)


def test_target_readiness(iris):
    assert sk.analyze(iris, "target").readiness()["class_balance"] == 100
    assert sk.analyze(iris.head(30), "target").readiness()["invalid_target"]
    assert sk.analyze(iris.head(52), "target", task="classification").invalid_target
    assert (
        sk.train(iris, "target", resources="auto", preset="quick").run_info["config"][
            "n_jobs"
        ]
        == 1
    )


def test_grouped_media():
    digits = load_digits()
    # Consecutive acquisition blocks stay together in this split.
    plan = sk.train_media(
        digits.images,
        digits.target,
        kind="image",
        groups=np.arange(len(digits.images)) // 100,
        mode="suggestion",
    )
    assert plan.validation == "grouped"


def test_command_alias(csv, capsys):
    main(["analiyes", str(csv), "target"])
    assert json.loads(capsys.readouterr().out)["class_balance"] == 100
