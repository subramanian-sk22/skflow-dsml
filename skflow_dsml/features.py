"""Fold-local feature compilation and seeded CPU models."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import (
    SelectPercentile,
    VarianceThreshold,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from .recipe import Graph, compile_graph, recipe


def documents(values: pd.Series) -> pd.Series:
    """Keep empty documents valid. O(B) time and space for B text bytes."""
    return values.fillna("").astype(str).map(lambda v: v if v.strip() else "__empty__")


def as_sparse(matrix: Any) -> csr_matrix:
    """Ensure CSR even for fully populated vocabularies. O(nnz+n) for sparse input,
    O(np) for dense input, O(nnz+n) output space.
    """
    return csr_matrix(matrix)


@dataclass
class Features:
    """Feature choices for one study."""

    num: list[str]
    cat: list[str]
    text: str | None
    graph: Graph
    seed: int = 42
    cls: bool = True
    indicators: bool = False
    ngrams: bool = False
    selector: str | None = None
    text_mode: str = "both"
    category_cap: int = 64
    legacy: bool = False
    engineer: bool = False

    def build(self, method: str) -> Pipeline:
        """Compile parallel feature branches and join in dependency order.

        Construction O(V+E+p) time and space. Vectorization of T tokens and
        vocabulary U takes O(T+U log U) typical time and O(nnz+U+n) space.
        """
        branches: list[tuple[str, Pipeline, str | list[str]]] = []
        for node in compile_graph(self.graph, recipe(self.num, self.cat, self.text)):
            if node == "num":
                use_flags = self.indicators and (
                    self.legacy or self.cls or method != "mean"
                )
                imp = (
                    KNNImputer(
                        n_neighbors=5,
                        keep_empty_features=True,
                        add_indicator=use_flags,
                    )
                    if method == "knn"
                    else SimpleImputer(
                        strategy="mean" if method == "mean" else "median",
                        keep_empty_features=True,
                        add_indicator=use_flags,
                    )
                )
                if method == "iterative":
                    from sklearn.experimental import enable_iterative_imputer
                    from sklearn.impute import IterativeImputer

                    if enable_iterative_imputer:
                        imp = IterativeImputer(
                            random_state=self.seed,
                            max_iter=6,
                            keep_empty_features=True,
                            add_indicator=use_flags,
                        )
                prep = (
                    StandardScaler()
                    if method == "native"
                    else make_pipeline(imp, StandardScaler())
                )
                if self.engineer and method != "native":
                    prep = make_pipeline(prep, FunctionTransformer(interactions))
                branches.append((node, prep, self.num))
            elif node == "cat":
                branches.append(
                    (
                        node,
                        make_pipeline(
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__missing__",
                                keep_empty_features=True,
                            ),
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                                min_frequency=2,
                                max_categories=self.category_cap,
                            )
                            if method == "native"
                            else OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=None if self.legacy else 2,
                                max_categories=None
                                if self.legacy
                                else self.category_cap,
                            ),
                        ),
                        self.cat,
                    )
                )
            elif node == "text" and self.text is not None:
                words = TfidfVectorizer(
                    max_features=2048,
                    token_pattern=r"(?u)\b\w+\b",
                    preprocessor=prepare_text,
                    ngram_range=(1, 2 if self.ngrams else 1),
                    sublinear_tf=self.ngrams,
                )
                vectorizer = (
                    FeatureUnion(
                        [
                            ("words", words),
                            (
                                "chars",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    max_features=1024,
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    )
                    if self.ngrams
                    else words
                )
                if self.ngrams and self.text_mode != "both":
                    vectorizer = vectorizer.transformer_list[
                        0 if self.text_mode == "words" else 1
                    ][1]
                branches.append(
                    (
                        node,
                        make_pipeline(FunctionTransformer(documents), vectorizer),
                        self.text,
                    )
                )
            elif node == "join":
                join = ColumnTransformer(branches, sparse_threshold=1.0)
        steps = [join]
        if self.text:
            steps.append(FunctionTransformer(as_sparse))
        if self.selector:
            steps.append(VarianceThreshold())
        if self.selector == "mutual_info":
            score = mutual_info_classif if self.cls else mutual_info_regression
            steps.append(
                SelectPercentile(partial(score, random_state=self.seed), percentile=80)
            )
        return make_pipeline(*steps)


def prepare_text(value: str) -> str:
    """Lowercase and handle punctuation-only inputs. O(B) time and space."""
    return value.lower() if any(c.isalnum() for c in value) else "__empty__"


def log_values(y: np.ndarray) -> np.ndarray:
    """Compress nonnegative training targets. O(n) time and space."""
    return np.log1p(y)


def invert_log(pred: np.ndarray) -> np.ndarray:
    """Restore predictions in the original unit with finite bounds."""
    return np.expm1(np.clip(pred, 0.0, 700.0))


def interactions(matrix: np.ndarray) -> np.ndarray:
    """Add squares and bounded adjacent products after fold-local standardization."""
    width = min(16, matrix.shape[1] - 1)
    return np.column_stack(
        (matrix, matrix**2, matrix[:, :width] * matrix[:, 1 : width + 1])
    )
