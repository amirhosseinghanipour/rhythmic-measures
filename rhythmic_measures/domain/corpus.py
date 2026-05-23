"""Immutable corpus view after cross-file alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpeakerIndex:
    ordered_codes: tuple[str, ...]
    code_to_id: dict[str, int]
    id_to_code: dict[int, str]

    @classmethod
    def from_speaker_series(cls, speakers: pd.Series) -> SpeakerIndex:
        codes = tuple(sorted(speakers.astype(str).str.strip().unique()))
        code_to_id = {c: i for i, c in enumerate(codes)}
        id_to_code = {i: c for c, i in code_to_id.items()}
        return cls(ordered_codes=codes, code_to_id=code_to_id, id_to_code=id_to_code)

    @property
    def n_speakers(self) -> int:
        return len(self.ordered_codes)


@dataclass(frozen=True)
class AlignedCorpus:
    duration_frame: pd.DataFrame
    intensity_frame: pd.DataFrame
    mfcc_frame: pd.DataFrame
    utterance_key: pd.Series
    speaker_index: SpeakerIndex
    speaker_class_ids: np.ndarray
    gender_labels: np.ndarray

    @property
    def n_utterances(self) -> int:
        return len(self.utterance_key)
