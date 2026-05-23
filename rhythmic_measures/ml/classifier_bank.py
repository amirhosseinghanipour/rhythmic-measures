"""Sklearn, gradient-boosting, and ensemble classifiers for the speaker-identification benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


class _LGBMArrayInput(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 200,
        num_leaves: int = 63,
        learning_rate: float = 0.1,
        device: str = "cpu",
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.device = device
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None):
        from lightgbm import LGBMClassifier

        self._model_ = LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            device=self.device,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )
        self._model_.fit(np.asarray(X), np.asarray(y), sample_weight=sample_weight)
        self.classes_ = self._model_.classes_
        self.n_features_in_ = self._model_.n_features_in_
        return self

    def predict(self, X):
        return self._model_.predict(np.asarray(X))

    def predict_proba(self, X):
        return self._model_.predict_proba(np.asarray(X))


def build_notebook_classifiers() -> dict[str, Any]:
    from xgboost import XGBClassifier

    return {
        "SVM-RBF": SVC(
            kernel="rbf", C=10, gamma="scale", probability=True, random_state=42
        ),
        "SVM-Linear": SVC(kernel="linear", C=1, probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": _LGBMArrayInput(
            n_estimators=200,
            num_leaves=63,
            learning_rate=0.1,
            device="cpu",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7, metric="euclidean", n_jobs=-1),
        "LDA": LinearDiscriminantAnalysis(solver="svd"),
    }


def build_xgboost_eer_classifier():
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
