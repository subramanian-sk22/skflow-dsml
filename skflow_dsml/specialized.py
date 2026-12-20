"""Offline learning from ordered observations, pixels, recordings and new batches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.preprocessing import StandardScaler

from .analysis import read_frame
from .quickstart import infer, train
from .study import Study


def image_features(images) -> pd.DataFrame:
    """Convert grayscale or RGB batches to pixels and spatial gradient features."""
    x = np.asarray(images, dtype=float)
    if x.ndim == 4 and x.shape[-1] == 3:
        x = x @ np.array([0.299, 0.587, 0.114])
    if (
        x.ndim != 3
        or not x.shape[0]
        or min(x.shape[1:]) < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite N x H x W or N x H x W x 3 pixels")
    h, w = x.shape[1:]
    if h * w > 4096:
        raise ValueError("Resize images to at most 4096 pixels before training")
    frame = pd.DataFrame(
        x.reshape(len(x), -1), columns=[f"px_{h}_{w}_{i}" for i in range(h * w)]
    )
    return frame.assign(
        horizontal=np.abs(np.diff(x, axis=2)).mean((1, 2)),
        vertical=np.abs(np.diff(x, axis=1)).mean((1, 2)),
    )


def audio_features(files) -> pd.DataFrame:
    """Extract amplitude, zero crossings and spectral energy from local WAV files."""
    rows = []
    for path in files:
        rate, raw = wavfile.read(Path(path))
        x = raw.astype(float)
        if raw.dtype == np.uint8:
            x -= 128
        if x.ndim == 2:
            x = x.mean(axis=1)
        if len(x) < 16 or not np.isfinite(x).all() or rate <= 0:
            raise ValueError("Use finite WAV recordings with at least 16 samples")
        x = x / max(float(np.abs(x).max()), 1e-12)
        power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        power /= max(float(power.sum()), 1e-12)
        hz = np.fft.rfftfreq(len(x), 1 / rate)
        bands = np.histogram(
            hz, bins=[0, 125, 250, 500, 1000, 2000, 4000, 8000, np.inf], weights=power
        )[0]
        rows.append(
            dict(
                duration=len(x) / rate,
                rms=np.sqrt(np.mean(x * x)),
                crossings=np.mean(np.diff(np.signbit(x))) * rate,
                centroid=hz @ power,
                **{f"band_{i}": v for i, v in enumerate(bands)},
            )
        )
    if not rows:
        raise ValueError("Provide local WAV recordings")
    return pd.DataFrame(rows)


def train_media(samples, labels, *, kind, groups=None, **settings):
    """Use one label per observation in the same order. Keep related clips grouped."""
    if kind not in ("image", "audio"):
        raise ValueError("Choose image or audio")
    f = image_features(samples) if kind == "image" else audio_features(samples)
    if groups is not None:
        f["source_group"] = np.asarray(groups)
        settings["group"] = "source_group"
    f["target"] = np.asarray(labels)
    return train(f, "target", **settings)


def forecast(
    data,
    target,
    *,
    time_col=None,
    lags=7,
    horizon=1,
    models=("linear", "forest"),
    seed=42,
):
    """Direct forecasts, one model per horizon, with a rolling-origin backtest."""
    f = read_frame(data)
    if (
        any(type(k) is not int or k < 1 for k in (lags, horizon))
        or len(f) < lags + 5 * horizon + 20
    ):
        raise ValueError("Supply positive lags and horizon with enough history")
    if time_col:
        times = pd.to_datetime(f[time_col], utc=True, errors="raise")
        if times.hasnans or times.duplicated().any() or time_col == target:
            raise ValueError("Require unique complete observation times")
        f = f.iloc[np.argsort(times.to_numpy())]
    y = f[target].astype(float).reset_index(drop=True)
    if not np.isfinite(y).all():
        raise ValueError("Resolve missing or infinite observations before forecasting")
    features = pd.DataFrame({f"lag{i}": y.shift(i) for i in range(lags)})
    records = []
    for step in range(1, horizon + 1):
        d = features.assign(response=y.shift(-step), origin=y.index).iloc[
            lags - 1 : -step
        ]
        study = Study(
            d,
            "response",
            "regression",
            time_col="origin",
            gap=step - 1,
            models=models,
            seed=seed,
        )
        chosen = study.run()
        # Refit the frozen selection on every completed observation for deployment.
        deployment = Study(
            d,
            "response",
            "regression",
            time_col="origin",
            gap=step - 1,
            models=models,
            seed=seed,
        )
        deployment.a = d[features.columns]
        deployment.u = d.response
        estimator = deployment.fit_candidate(chosen.selection)
        value = estimator.predict(features.tail(1))[0]
        records.append(
            dict(
                step=step,
                prediction=float(value),
                backtest_mae=chosen.score,
                pipeline=chosen.selection,
            )
        )
    return pd.DataFrame(records)


class Incremental:
    """Numeric SGD with a fixed initial scaler and class set."""

    def __init__(self, data, target, *, task=None, seed=42):
        f = read_frame(data)
        self.target = target
        self.fields = list(f.drop(columns=target))
        self.task = task or infer(f[target])
        if self.task not in ("classification", "regression"):
            raise ValueError("Choose classification or regression")
        self.scaler = StandardScaler().fit(self._matrix(f[self.fields]))
        self.estimator = (
            SGDClassifier(loss="log_loss", random_state=seed)
            if self.task == "classification"
            else SGDRegressor(random_state=seed)
        )
        self.estimator.fit(
            self.scaler.transform(self._matrix(f[self.fields])), f[target]
        )
        self.seen = len(f)

    def _matrix(self, x):
        if set(x) != set(self.fields) or not x.columns.is_unique or not self.fields:
            raise ValueError("Supply the original numeric feature schema")
        a = x[self.fields].to_numpy(float)
        if not np.isfinite(a).all():
            raise ValueError("Incremental training requires finite numeric features")
        return a

    def update(self, data):
        f = read_frame(data)
        x = self.scaler.transform(self._matrix(f.drop(columns=self.target)))
        y = f[self.target]
        if y.isna().any() or (
            self.task == "classification" and not y.isin(self.estimator.classes_).all()
        ):
            raise ValueError("Use known, complete labels")
        self.estimator.partial_fit(x, y)
        self.seen += len(f)
        return self

    def predict(self, rows):
        return pd.Series(
            self.estimator.predict(self.scaler.transform(self._matrix(rows))),
            index=rows.index,
        )
