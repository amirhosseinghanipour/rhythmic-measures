from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif

from rhythmic_measures.analysis.stepwise_wilks import (
    anova_f_ratio,
    scatter_matrices,
    stepwise_wilks,
    wilks_lambda,
)


def _toy(seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(6), 40)
    means = rng.normal(size=(6, 5)) * np.array([2.0, 1.0, 0.5, 0.0, 0.0])
    X = means[y] + rng.normal(size=(len(y), 5))
    X = np.column_stack([X, X[:, 0] * 3.0 + 1e-9 * rng.normal(size=len(y))])  # near-duplicate of f0
    return X, y, [f"f{i}" for i in range(X.shape[1])]


def test_step1_F_equals_anova_F():
    X, y, names = _toy()
    tab = stepwise_wilks(X, y, names, k=3)
    F_anova, _ = f_classif(X, y)
    j = names.index(tab.loc[0, "feature"])
    assert np.isclose(tab.loc[0, "F_to_enter"], F_anova[j], rtol=1e-10)
    assert np.isclose(tab.loc[0, "F_to_enter"], np.nanmax(F_anova), rtol=1e-10)


def test_lambda_matches_determinant_ratio_and_decreases():
    X, y, names = _toy()
    tab = stepwise_wilks(X, y, names, k=4)
    sc = scatter_matrices(X, y)
    S = [names.index(f) for f in tab["feature"]]
    for i in range(len(S)):
        assert np.isclose(tab.loc[i, "wilks_lambda"], wilks_lambda(sc, S[: i + 1]), rtol=1e-8)
    assert (np.diff(tab["wilks_lambda"]) < 0).all()


def test_near_duplicate_blocked_by_tolerance():
    X, y, names = _toy()
    tab = stepwise_wilks(X, y, names, k=5)
    assert not ({"f0", "f5"} <= set(tab["feature"]))


def test_scale_invariance():
    X, y, names = _toy()
    a = stepwise_wilks(X, y, names, k=3)
    b = stepwise_wilks(X * np.arange(1, X.shape[1] + 1), y, names, k=3)
    assert list(a["feature"]) == list(b["feature"])
    assert np.allclose(a["wilks_lambda"], b["wilks_lambda"])


def test_anova_matches_f_classif():
    X, y, names = _toy()
    r = anova_f_ratio(X, y, names).set_index("feature")
    F_anova, _ = f_classif(X, y)
    for j, n in enumerate(names):
        assert np.isclose(r.loc[n, "F_ratio"], F_anova[j], rtol=1e-10)
