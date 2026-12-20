"""Offline tabular and text AutoML."""

from .analysis import Analysis, analyze
from .api import AutoML, refit
from .dataset import Dataset, read_csv
from .diagnostics import check_batch
from .insights import clean, drift_check, engineer, leakage_check
from .memory import experiments
from .optimization import (
    confidence,
    ensemble,
    find,
    hardware,
    improve_model,
    overfitting_check,
)
from .portable import dashboard, export_code
from .predictor import Predictor
from .provenance import __version__, fingerprint
from .quickstart import train
from .specialized import (
    Incremental,
    audio_features,
    forecast,
    image_features,
    train_media,
)
from .study import Study

analiyes = analyze
analyse = analyze
incremental = Incremental

__all__ = [
    "clean",
    "drift_check",
    "engineer",
    "leakage_check",
    "experiments",
    "find",
    "hardware",
    "improve_model",
    "overfitting_check",
    "ensemble",
    "confidence",
    "dashboard",
    "export_code",
    "Incremental",
    "incremental",
    "image_features",
    "audio_features",
    "train_media",
    "forecast",
    "analiyes",
    "run",
    "quality_score",
    "analyse",
    "Analysis",
    "analyze",
    "AutoML",
    "Dataset",
    "Predictor",
    "Study",
    "train",
    "check_batch",
    "fingerprint",
    "read_csv",
    "refit",
    "__version__",
]


def quality_score(data, target=None):
    """Return the structural quality score from zero to 100."""
    return analyze(data, target).quality_score


def run(keyword, *args, **kwargs):
    """Dispatch only documented public operations. Spaces and hyphens are accepted."""
    actions = {
        "analyze": analyze,
        "analyse": analyze,
        "analiyes": analyze,
        "quality_score": quality_score,
        "find": find,
        "clean": clean,
        "engineer": engineer,
        "leakage_check": leakage_check,
        "train": train,
        "improve_model": improve_model,
        "overfitting_check": overfitting_check,
        "diagnose": Predictor.diagnose,
        "drift_check": drift_check,
        "confidence": confidence,
        "ensemble": ensemble,
        "forecast": forecast,
        "incremental": incremental,
        "train_media": train_media,
        "experiments": experiments,
        "hardware": hardware,
        "export_code": export_code,
        "dashboard": dashboard,
        "image_features": image_features,
        "audio_features": audio_features,
    }
    name = "_".join(keyword.lower().replace("-", " ").split())
    if name not in actions:
        raise ValueError("Choose a keyword from " + ", ".join(sorted(actions)))
    return actions[name](*args, **kwargs)
