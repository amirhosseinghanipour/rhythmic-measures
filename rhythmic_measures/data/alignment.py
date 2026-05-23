"""Utterance identity and ordering shared across modality-specific CSV exports."""

from __future__ import annotations

import pandas as pd

UTTERANCE_KEY_COLUMN = "_utterance_key"


def utterance_key_from_duration_row(row: pd.Series) -> str:
    spk = str(row["speaker"]).strip()
    gender = str(row["gender"]).strip()
    sentence = int(row["sentence"])
    repetition = str(row["repetition"]).strip()
    return f"{spk}-{gender}-{sentence:02d}-{repetition}"


def attach_keys_duration(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out[UTTERANCE_KEY_COLUMN] = out.apply(utterance_key_from_duration_row, axis=1)
    return out


def attach_keys_from_filename(
    frame: pd.DataFrame, column: str = "fileName"
) -> pd.DataFrame:
    out = frame.copy()
    out[UTTERANCE_KEY_COLUMN] = out[column].astype(str).str.strip()
    return out


def sort_and_reindex_by_key(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values(UTTERANCE_KEY_COLUMN).reset_index(drop=True)
    return out


def assert_keys_aligned(*frames: pd.DataFrame) -> None:
    if not frames:
        return
    ref = frames[0][UTTERANCE_KEY_COLUMN]
    for i, df in enumerate(frames[1:], start=1):
        other = df[UTTERANCE_KEY_COLUMN]
        if not ref.equals(other):
            raise ValueError(
                f"Utterance key ordering mismatch between block 0 and block {i} after sort."
            )


def speaker_class_from_key_series(
    keys: pd.Series, speaker_index: dict[str, int]
) -> pd.Series:
    def _code(k: str) -> str:
        return str(k).split("-")[0].strip()

    return pd.Series(
        [speaker_index[_code(k)] for k in keys], dtype="int64", index=keys.index
    )
