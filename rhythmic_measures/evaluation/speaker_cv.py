"""Deprecated aliases for cross-validation splitters; import from ``cv_splits`` instead."""

from rhythmic_measures.evaluation.cv_splits import (  # noqa: F401
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_STATE,
    make_speaker_cv,
    make_utterance_cv,
    speaker_groups,
    speaker_holdout_split,
    speaker_train_val_split,
)
