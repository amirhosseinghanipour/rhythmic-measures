"""Column grouping for modality blocks."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from rhythmic_measures.data.alignment import UTTERANCE_KEY_COLUMN


@dataclass(frozen=True)
class FeatureColumnBundle:
    duration_predictors: tuple[str, ...]
    intensity_predictors: tuple[str, ...]
    mfcc_static_and_deltas: tuple[str, ...]
    mfcc_only_predictors: tuple[str, ...]

    @classmethod
    def from_frames(
        cls,
        duration: pd.DataFrame,
        intensity: pd.DataFrame,
        mfcc: pd.DataFrame,
    ) -> FeatureColumnBundle:
        dur_meta = {"speaker", "gender", "sentence", "repetition", UTTERANCE_KEY_COLUMN}
        int_meta = {
            "fileName",
            "speaker",
            "sex",
            "sentence",
            "repetition",
            UTTERANCE_KEY_COLUMN,
        }
        mfcc_meta = int_meta.copy()

        dcols = tuple(c for c in duration.columns if c not in dur_meta)
        icols = tuple(c for c in intensity.columns if c not in int_meta)
        m_all = tuple(c for c in mfcc.columns if c not in mfcc_meta)
        m_only = tuple(c for c in m_all if c not in set(icols))

        return cls(
            duration_predictors=dcols,
            intensity_predictors=icols,
            mfcc_static_and_deltas=m_all,
            mfcc_only_predictors=m_only,
        )
