"""Strategy interface for repeatable train-validation splits."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

import numpy as np

from rhythmic_measures.evaluation.cv_splits import (
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_STATE,
    make_speaker_cv,
    make_utterance_cv,
    speaker_groups,
)


class CrossValidationProtocol(ABC):
    @abstractmethod
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        yield  # pragma: no cover


class UtteranceStratifiedCVProtocol(CrossValidationProtocol):
    def __init__(
        self,
        n_splits: int = DEFAULT_CV_SPLITS,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self._skf = make_utterance_cv(n_splits=n_splits, random_state=random_state)

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        return self._skf.split(X, y)


class StratifiedKFoldProtocol(UtteranceStratifiedCVProtocol):
    """Alias for utterance-level stratified CV."""


class SpeakerIndependentCVProtocol(CrossValidationProtocol):
    """Optional: entire talkers held out per fold (not used by default)."""

    def __init__(
        self,
        n_splits: int = DEFAULT_CV_SPLITS,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self._sgkf = make_speaker_cv(n_splits=n_splits, random_state=random_state)

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        g = speaker_groups(y) if groups is None else groups
        return self._sgkf.split(X, y, g)
