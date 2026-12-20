"""Local trusted model snapshots. Integrity checks are not proof of authorship."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import pickle
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .provenance import environment
from .reporting import cards

# Only the model classes used by this package and their array reconstructors.
# This is defense in depth. A pickle format still requires trusted provenance.
_ALLOWED = {
    "builtins": "slice set frozenset complex",
    "functools": "partial",
    "numpy": "dtype ndarray float32 float64 int64 int32 bool_",
    "numpy._core.multiarray": "_reconstruct scalar",
    "numpy._core.numeric": "_frombuffer",
    "numpy.random._mt19937": "MT19937",
    "numpy.random._pcg64": "PCG64",
    "numpy.random._pickle": (
        "__bit_generator_ctor __generator_ctor __randomstate_ctor"
    ),
    "numpy.random.bit_generator": "SeedSequence __pyx_unpickle_SeedSequence",
    "pandas._libs.internals": "_unpickle_block",
    "pandas.core.frame": "DataFrame",
    "pandas.core.indexes.base": "Index _new_Index",
    "pandas.core.indexes.range": "RangeIndex",
    "pandas.core.internals.managers": "BlockManager",
    "scipy.sparse._csr": "csr_matrix csr_array",
    "scipy.sparse._csc": "csc_matrix csc_array",
    "skflow_dsml.features": (
        "as_sparse documents prepare_text log_values invert_log interactions"
    ),
    "skflow_dsml.predictor": "Predictor",
    "skflow_dsml.rules": "Rules",
    "skflow_dsml.selection": "SoftVote",
    "sklearn._loss.link": "IdentityLink Interval MultinomialLogit LogitLink",
    "sklearn._loss.loss": "HalfMultinomialLoss HalfSquaredError HalfBinomialLoss",
    "sklearn.calibration": (
        "CalibratedClassifierCV _CalibratedClassifier _SigmoidCalibration"
    ),
    "sklearn.compose._target": "TransformedTargetRegressor",
    "sklearn.compose._column_transformer": "ColumnTransformer _RemainderColsList",
    "sklearn.dummy": "DummyClassifier DummyRegressor",
    "sklearn.utils.validation": "check_array",
    "sklearn.ensemble._forest": (
        "ExtraTreesClassifier ExtraTreesRegressor RandomForestClassifier "
        "RandomForestRegressor"
    ),
    "sklearn.ensemble._gb": "GradientBoostingClassifier GradientBoostingRegressor",
    "sklearn.ensemble._hist_gradient_boosting.binning": "_BinMapper",
    "sklearn.ensemble._hist_gradient_boosting.gradient_boosting": (
        "HistGradientBoostingClassifier HistGradientBoostingRegressor"
    ),
    "sklearn.ensemble._hist_gradient_boosting.predictor": "TreePredictor",
    "sklearn.feature_extraction.text": "TfidfTransformer TfidfVectorizer",
    "sklearn.feature_selection._mutual_info": (
        "mutual_info_classif mutual_info_regression"
    ),
    "sklearn.feature_selection._univariate_selection": "SelectPercentile",
    "sklearn.feature_selection._variance_threshold": "VarianceThreshold",
    "sklearn.impute._base": "MissingIndicator SimpleImputer",
    "sklearn.impute._iterative": "IterativeImputer _ImputerTriplet",
    "sklearn.impute._knn": "KNNImputer",
    "sklearn.linear_model._bayes": "BayesianRidge",
    "sklearn.linear_model._logistic": "LogisticRegression",
    "sklearn.linear_model._ridge": "Ridge RidgeClassifier",
    "sklearn.linear_model._stochastic_gradient": "SGDClassifier SGDRegressor",
    "sklearn.metrics._dist_metrics": "EuclideanDistance64 newObj",
    "sklearn.naive_bayes": "GaussianNB",
    "sklearn.neighbors._classification": "KNeighborsClassifier",
    "sklearn.neighbors._kd_tree": "KDTree newObj",
    "sklearn.neighbors._regression": "KNeighborsRegressor",
    "sklearn.pipeline": "FeatureUnion Pipeline",
    "sklearn.preprocessing._data": "StandardScaler RobustScaler",
    "sklearn.preprocessing._encoders": "OneHotEncoder OrdinalEncoder",
    "sklearn.preprocessing._function_transformer": "FunctionTransformer",
    "sklearn.preprocessing._label": "LabelBinarizer",
    "sklearn.svm._classes": "SVC SVR",
    "sklearn.tree._classes": (
        "DecisionTreeClassifier DecisionTreeRegressor ExtraTreeClassifier "
        "ExtraTreeRegressor"
    ),
    "sklearn.tree._tree": "Tree",
    "_loss": (
        "CyHalfBinomialLoss CyHalfMultinomialLoss CyHalfSquaredError "
        "__pyx_unpickle_CyHalfMultinomialLoss __pyx_unpickle_CyHalfBinomialLoss "
        "__pyx_unpickle_CyHalfSquaredError"
    ),
}


class _Reader(pickle.Unpickler):
    """Reject globals outside the supported scientific model format."""

    def find_class(self, module: str, name: str) -> Any:
        """Resolve only explicit, known class and function names."""
        lookup = module.replace("numpy.core.", "numpy._core.")
        if name not in _ALLOWED.get(lookup, "").split():
            raise ValueError(
                f"Unsupported model component {module}.{name}. "
                "Re-export with supported estimators."
            )
        return super().find_class(module, name)


def _metadata(model: Any) -> dict[str, Any]:
    """Describe a predictor independently of its binary payload."""
    env = environment()
    return dict(
        format=1,
        skflow=env["skflow"],
        sklearn=env["packages"]["scikit-learn"],
        schema=dict(fields=model.fields, numeric=model.num, classification=model.cls),
    )


def save(model: Any, path: str | Path) -> None:
    """Atomically save a fitted predictor, e.g. model.save('model.skf')."""
    dest = Path(path)
    payload = pickle.dumps(model, protocol=5)
    header = json.dumps(_metadata(model), sort_keys=True).encode() + b"\n"
    checksum = hashlib.sha256(header)
    checksum.update(payload)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(checksum.hexdigest().encode() + b"\n" + header)
            out.write(payload)
            out.close()
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    cards(model.summary(), dest)


def load(path: str | Path) -> Any:
    """Check integrity and versions before deserializing a trusted local file."""
    from .predictor import Predictor

    warnings.warn(
        "Load only trusted SKFlow models. Pickle can execute code. "
        "Checksums detect corruption, not forgery.",
        UserWarning,
        stacklevel=2,
    )
    with Path(path).open("rb") as stream:
        digest = stream.readline(65).strip()
        header = stream.readline(2**22)
        payload = stream.read()
    check = hashlib.sha256(header)
    check.update(payload)
    if not hmac.compare_digest(check.hexdigest().encode(), digest):
        raise ValueError("Checksum mismatch. File damaged. Re-export a trusted model.")
    meta = json.loads(header)
    env = environment()
    if (
        meta.get("format") != 1
        or meta.get("skflow") not in (env["skflow"], "0.6.0", "0.7.0", "0.8.0", "0.9.0")
        or (meta.get("sklearn") != env["packages"]["scikit-learn"])
    ):
        raise ValueError(
            "Version mismatch. Use the original SKFlow and sklearn versions."
        )
    schema = meta.get("schema")
    if not isinstance(schema, dict) or not schema.get("fields"):
        raise ValueError("Missing model schema. Re-export the original predictor.")
    try:
        model = _Reader(io.BytesIO(payload)).load()
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError) as exc:
        raise ValueError("Invalid model data. Re-export in this environment.") from exc
    if not isinstance(model, Predictor) or meta != {
        **_metadata(model),
        "skflow": meta["skflow"],
    }:
        raise ValueError("Model schema mismatch. Restore the original file.")
    return model
