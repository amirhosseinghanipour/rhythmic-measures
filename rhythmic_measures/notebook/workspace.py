"""In-memory workspace: modality matrices, predictor names, and per-study design bundles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rhythmic_measures.domain.corpus import AlignedCorpus
from rhythmic_measures.features.bundle import FeatureColumnBundle
from rhythmic_measures.notebook.constants import (
    NOTEBOOK_STUDY_KEYS,
    STUDY_ID_BY_NOTEBOOK_KEY,
)
from rhythmic_measures.studies.matrix_factory import StudyMatrixFactory


@dataclass
class NotebookWorkspace:
    corpus: AlignedCorpus
    columns: FeatureColumnBundle
    X_dur: np.ndarray
    X_int: np.ndarray
    X_mfcc_only: np.ndarray
    X_mfcc_all: np.ndarray
    X_int_dur: np.ndarray
    X_int_mfcc: np.ndarray
    X_dur_mfcc: np.ndarray
    X_all: np.ndarray
    y: np.ndarray
    gender_dur: np.ndarray
    gender_int: np.ndarray
    gender_mfcc: np.ndarray
    DUR_FEATS: list[str]
    INT_FEATS: list[str]
    MFCC_ONLY: list[str]
    MFCC_STATIC_FEATS: list[str]
    STUDIES: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]

    @property
    def N_SPEAKERS(self) -> int:
        return self.corpus.speaker_index.n_speakers

    @property
    def ID_TO_SPEAKER(self) -> dict[int, str]:
        return dict(self.corpus.speaker_index.id_to_code)

    @property
    def y_dur(self) -> np.ndarray:
        return self.y

    @property
    def y_int(self) -> np.ndarray:
        return self.y

    @property
    def y_mfcc(self) -> np.ndarray:
        return self.y


def build_notebook_workspace(
    corpus: AlignedCorpus, columns: FeatureColumnBundle
) -> NotebookWorkspace:
    dur_cols = list(columns.duration_predictors)
    int_cols = list(columns.intensity_predictors)
    mfcc_only = list(columns.mfcc_only_predictors)
    mfcc_static = list(columns.mfcc_static_and_deltas)

    d = corpus.duration_frame
    ins = corpus.intensity_frame
    m = corpus.mfcc_frame

    X_dur = d[dur_cols].to_numpy(dtype=np.float32, copy=False)
    X_int = ins[int_cols].to_numpy(dtype=np.float32, copy=False)
    X_mfcc_only = m[mfcc_only].to_numpy(dtype=np.float32, copy=False)
    X_mfcc_all = m[mfcc_static].to_numpy(dtype=np.float32, copy=False)

    X_int_dur = np.hstack([X_int, X_dur]).astype(np.float32, copy=False)
    X_int_mfcc = np.hstack([X_int, X_mfcc_only]).astype(np.float32, copy=False)
    X_dur_mfcc = np.hstack([X_dur, X_mfcc_only]).astype(np.float32, copy=False)
    X_all = np.hstack([X_dur, X_mfcc_all]).astype(np.float32, copy=False)

    y = corpus.speaker_class_ids
    gender = corpus.gender_labels

    factory = StudyMatrixFactory(corpus, columns)
    studies: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key in NOTEBOOK_STUDY_KEYS:
        sid = STUDY_ID_BY_NOTEBOOK_KEY[key]
        bundle = factory.build(sid)
        studies[key] = (
            bundle.design_matrix,
            bundle.speaker_labels,
            bundle.gender_labels,
        )

    return NotebookWorkspace(
        corpus=corpus,
        columns=columns,
        X_dur=X_dur,
        X_int=X_int,
        X_mfcc_only=X_mfcc_only,
        X_mfcc_all=X_mfcc_all,
        X_int_dur=X_int_dur,
        X_int_mfcc=X_int_mfcc,
        X_dur_mfcc=X_dur_mfcc,
        X_all=X_all,
        y=y,
        gender_dur=gender,
        gender_int=gender,
        gender_mfcc=gender,
        DUR_FEATS=dur_cols,
        INT_FEATS=int_cols,
        MFCC_ONLY=mfcc_only,
        MFCC_STATIC_FEATS=mfcc_static,
        STUDIES=studies,
    )
