"""Human-readable keys for the per-study design-matrix registry."""

from __future__ import annotations

from rhythmic_measures.domain.studies import StudyId

NOTEBOOK_STUDY_KEYS: tuple[str, ...] = (
    "Intensity",
    "Duration",
    "MFCC",
    "Int+Dur",
    "Int+MFCC",
    "Dur+MFCC",
    "All",
)

STUDY_ID_BY_NOTEBOOK_KEY: dict[str, StudyId] = {
    "Intensity": StudyId.INTENSITY,
    "Duration": StudyId.DURATION,
    "MFCC": StudyId.MFCC,
    "Int+Dur": StudyId.INTENSITY_DURATION,
    "Int+MFCC": StudyId.INTENSITY_MFCC,
    "Dur+MFCC": StudyId.DURATION_MFCC,
    "All": StudyId.FULL,
}
