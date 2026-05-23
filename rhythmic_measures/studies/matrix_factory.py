"""Factory for block-concatenated design matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rhythmic_measures.domain.corpus import AlignedCorpus
from rhythmic_measures.domain.studies import StudyId
from rhythmic_measures.features.bundle import FeatureColumnBundle


@dataclass(frozen=True)
class StudyMatrixBundle:
    study_id: StudyId
    design_matrix: np.ndarray
    column_names: tuple[str, ...]
    speaker_labels: np.ndarray
    gender_labels: np.ndarray


class StudyMatrixFactory:
    def __init__(self, corpus: AlignedCorpus, columns: FeatureColumnBundle) -> None:
        self._corpus = corpus
        self._columns = columns

    def build_all(self) -> dict[StudyId, StudyMatrixBundle]:
        return {sid: self.build(sid) for sid in StudyId}

    def build(self, study_id: StudyId) -> StudyMatrixBundle:
        c = self._corpus
        col = self._columns

        if study_id is StudyId.INTENSITY:
            X, names = self._block(c.intensity_frame, col.intensity_predictors)
        elif study_id is StudyId.DURATION:
            X, names = self._block(c.duration_frame, col.duration_predictors)
        elif study_id is StudyId.MFCC:
            X, names = self._block(c.mfcc_frame, col.mfcc_only_predictors)
        elif study_id is StudyId.INTENSITY_DURATION:
            Xi, ni = self._block(c.intensity_frame, col.intensity_predictors)
            Xd, nd = self._block(c.duration_frame, col.duration_predictors)
            X, names = self._hstack((Xi, Xd), (ni, nd))
        elif study_id is StudyId.INTENSITY_MFCC:
            Xi, ni = self._block(c.intensity_frame, col.intensity_predictors)
            Xm, nm = self._block(c.mfcc_frame, col.mfcc_only_predictors)
            X, names = self._hstack((Xi, Xm), (ni, nm))
        elif study_id is StudyId.DURATION_MFCC:
            Xd, nd = self._block(c.duration_frame, col.duration_predictors)
            Xm, nm = self._block(c.mfcc_frame, col.mfcc_only_predictors)
            X, names = self._hstack((Xd, Xm), (nd, nm))
        elif study_id is StudyId.FULL:
            Xd, nd = self._block(c.duration_frame, col.duration_predictors)
            Xm, nm = self._block(c.mfcc_frame, col.mfcc_static_and_deltas)
            X, names = self._hstack((Xd, Xm), (nd, nm))
        else:
            raise ValueError(f"Unsupported study: {study_id}")

        return StudyMatrixBundle(
            study_id=study_id,
            design_matrix=X,
            column_names=names,
            speaker_labels=c.speaker_class_ids,
            gender_labels=c.gender_labels,
        )

    @staticmethod
    def _block(
        frame: pd.DataFrame, predictors: tuple[str, ...]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        X = frame[list(predictors)].to_numpy(dtype=np.float32, copy=False)
        return X, predictors

    @staticmethod
    def _hstack(
        blocks: tuple[np.ndarray, ...],
        name_groups: tuple[tuple[str, ...], ...],
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        X = np.hstack(blocks).astype(np.float32, copy=False)
        names: tuple[str, ...] = tuple(n for group in name_groups for n in group)
        return X, names
