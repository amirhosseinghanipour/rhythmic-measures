"""Symbolic identifiers for multi-study experimental designs."""

from __future__ import annotations

from enum import Enum


class StudyId(str, Enum):
    INTENSITY = "intensity_rhythm"
    DURATION = "durational_rhythm"
    MFCC = "mfcc_static_delta"
    INTENSITY_DURATION = "intensity_plus_duration"
    INTENSITY_MFCC = "intensity_plus_mfcc"
    DURATION_MFCC = "duration_plus_mfcc"
    FULL = "duration_intensity_mfcc"

    @property
    def manuscript_label(self) -> str:
        return {
            StudyId.INTENSITY: "Intensity rhythm",
            StudyId.DURATION: "Durational rhythm",
            StudyId.MFCC: "MFCC (static, delta, double-delta)",
            StudyId.INTENSITY_DURATION: "Intensity + duration",
            StudyId.INTENSITY_MFCC: "Intensity + MFCC",
            StudyId.DURATION_MFCC: "Duration + MFCC",
            StudyId.FULL: "Full feature set",
        }[self]
