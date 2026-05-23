"""Cross-validation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rhythmic_measures.evaluation.cv_splits import (
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_STATE,
    make_utterance_cv,
)
from rhythmic_measures.evaluation.metrics import (
    macro_averaged_one_vs_rest_eer as multiclass_eer,
)


def make_tsne(**kwargs):
    try:
        return TSNE(**kwargs, max_iter=1000)
    except TypeError:
        return TSNE(**kwargs, n_iter=1000)


def get_cv_proba(
    X: np.ndarray,
    y: np.ndarray,
    clf,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    skf = make_utterance_cv(n_splits=n_splits, random_state=random_state)
    y_true_all: list[int] = []
    y_proba_all: list[np.ndarray] = []
    for tr_idx, val_idx in skf.split(X, y):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X[tr_idx], y[tr_idx])
        proba = pipe.predict_proba(X[val_idx])
        y_true_all.extend(y[val_idx].tolist())
        y_proba_all.append(proba)
    return np.array(y_true_all), np.vstack(y_proba_all)


def get_cv_predictions(
    X: np.ndarray,
    y: np.ndarray,
    clf,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    skf = make_utterance_cv(n_splits=n_splits, random_state=random_state)
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    for tr_idx, val_idx in skf.split(X, y):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X[tr_idx], y[tr_idx])
        preds = pipe.predict(X[val_idx])
        y_true_all.extend(y[val_idx].tolist())
        y_pred_all.extend(preds.tolist())
    return np.array(y_true_all), np.array(y_pred_all)


__all__ = [
    "make_tsne",
    "get_cv_proba",
    "get_cv_predictions",
    "multiclass_eer",
    "StratifiedKFold",
]
