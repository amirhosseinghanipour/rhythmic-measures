"""Cross-validation splitters."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
)


DEFAULT_CV_SPLITS = 10
DEFAULT_RANDOM_STATE = 42


def make_utterance_cv(
    n_splits: int = DEFAULT_CV_SPLITS,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def make_speaker_cv(
    n_splits: int = DEFAULT_CV_SPLITS,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def speaker_groups(y: np.ndarray) -> np.ndarray:
    return np.asarray(y, dtype=np.int64)


def speaker_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    *,
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def speaker_holdout_split(
    X: np.ndarray,
    y: np.ndarray,
    *,
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    groups = speaker_groups(y)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(gss.split(X, y, groups=groups))
