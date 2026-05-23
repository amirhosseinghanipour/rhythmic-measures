"""Isolate I/O and validation from analysis code."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from rhythmic_measures.config.paths import CorpusFileLayout
from rhythmic_measures.data import alignment as aln
from rhythmic_measures.domain.corpus import AlignedCorpus, SpeakerIndex


class CorpusRepository(ABC):
    @abstractmethod
    def load_aligned(self) -> AlignedCorpus:
        raise NotImplementedError


class CsvCorpusRepository(CorpusRepository):
    def __init__(self, layout: CorpusFileLayout) -> None:
        layout.assert_all_exist()
        self._layout = layout

    def load_aligned(self) -> AlignedCorpus:
        dur = pd.read_csv(self._layout.duration_csv)
        ints = pd.read_csv(self._layout.intensity_csv)
        mfcc = pd.read_csv(self._layout.mfcc_csv)

        for df in (dur, ints, mfcc):
            df.columns = df.columns.str.strip()

        dur = aln.attach_keys_duration(dur)
        ints = aln.attach_keys_from_filename(ints)
        mfcc = aln.attach_keys_from_filename(mfcc)

        sizes = {len(dur), len(ints), len(mfcc)}
        if len(sizes) != 1:
            raise ValueError(
                f"Inconsistent row counts across modality tables: duration={len(dur)}, "
                f"intensity={len(ints)}, mfcc={len(mfcc)}"
            )

        set_dur, set_int, set_mfcc = (
            set(dur[aln.UTTERANCE_KEY_COLUMN]),
            set(ints[aln.UTTERANCE_KEY_COLUMN]),
            set(mfcc[aln.UTTERANCE_KEY_COLUMN]),
        )
        if set_dur != set_int or set_dur != set_mfcc:
            raise ValueError(
                "Utterance identifier set differs across CSV exports "
                f"(only in duration: {len(set_dur - set_int)}, "
                f"only in intensity: {len(set_int - set_dur)})."
            )

        dur = aln.sort_and_reindex_by_key(dur)
        ints = aln.sort_and_reindex_by_key(ints)
        mfcc = aln.sort_and_reindex_by_key(mfcc)
        aln.assert_keys_aligned(dur, ints, mfcc)

        keys = dur[aln.UTTERANCE_KEY_COLUMN].copy()
        speaker_index = SpeakerIndex.from_speaker_series(dur["speaker"])
        speaker_ids = aln.speaker_class_from_key_series(
            keys, speaker_index.code_to_id
        ).to_numpy()

        gender_dur = dur["gender"].astype(str).str.strip().to_numpy()
        gender_int = ints["sex"].astype(str).str.strip().to_numpy()
        if (gender_dur != gender_int).any():
            raise ValueError(
                "Sex/gender column mismatch between duration and intensity tables."
            )

        if not (
            aln.speaker_class_from_key_series(
                ints[aln.UTTERANCE_KEY_COLUMN], speaker_index.code_to_id
            ).to_numpy()
            == speaker_ids
        ).all():
            raise ValueError(
                "Speaker index derived from intensity keys disagrees with duration."
            )

        return AlignedCorpus(
            duration_frame=dur,
            intensity_frame=ints,
            mfcc_frame=mfcc,
            utterance_key=keys,
            speaker_index=speaker_index,
            speaker_class_ids=speaker_ids,
            gender_labels=gender_dur,
        )
