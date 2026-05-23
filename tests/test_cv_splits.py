from __future__ import annotations

import numpy as np

from rhythmic_measures.evaluation.cv_splits import (
    make_speaker_cv,
    make_utterance_cv,
    speaker_holdout_split,
)


def test_utterance_cv_can_split_same_talker_across_folds():
    y = np.repeat(np.arange(24), 108)
    X = np.zeros((len(y), 4))
    skf = make_utterance_cv(n_splits=10, random_state=42)
    saw_shared_talker = False
    for tr, val in skf.split(X, y):
        if set(y[tr]) & set(y[val]):
            saw_shared_talker = True
            break
    assert saw_shared_talker


def test_speaker_holdout_no_talkers_in_both_splits():
    y = np.repeat(np.arange(24), 108)
    X = np.zeros((len(y), 4))
    tr, val = speaker_holdout_split(X, y, test_size=0.2, random_state=42)
    assert set(y[tr]).isdisjoint(set(y[val]))


def test_speaker_cv_no_talkers_in_both_splits():
    y = np.repeat(np.arange(24), 108)
    X = np.zeros((len(y), 4))
    groups = y
    sgkf = make_speaker_cv(n_splits=10, random_state=42)
    for tr, val in sgkf.split(X, y, groups):
        assert set(y[tr]).isdisjoint(set(y[val]))
