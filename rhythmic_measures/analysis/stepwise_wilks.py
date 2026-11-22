"""Forward stepwise discriminant feature selection by Wilks' lambda.

At each step the candidate that most lowers Wilks' lambda,

    Lambda(S) = det(W_SS) / det(T_SS),

given the features already entered is added, where W is the pooled
within-group SSCP matrix and T the total SSCP matrix (Rao 1973; Klecka 1980).
Selection is forward-only (no removal step) and stops after ``k`` features.

For a candidate j with q features already entered, the partial lambda is

    Lambda_j|S = Lambda(S + j) / Lambda(S) = W_jj.S / T_jj.S,

the ratio of the candidate's within-group to total variance after the entered
features have been partialled out, and

    F-to-enter = (n - g - q) / (g - 1) * (1 - Lambda_j|S) / Lambda_j|S,
    df = (g - 1, n - g - q).

At step 1 (q = 0) this is exactly the one-way ANOVA F of the feature, which the
caller can check against ``sklearn.feature_selection.f_classif``.

Tolerance is W_jj.S / W_jj, the share of the candidate's within-group variance
not explained by the entered features (the SPSS DISCRIMINANT definition). A
candidate whose tolerance is below ``min_tolerance`` cannot enter.

Wilks' lambda is invariant to rescaling of individual features, so the result
does not depend on standardisation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_MIN_TOLERANCE = 0.001


@dataclass(frozen=True)
class ScatterMatrices:
    within: np.ndarray
    total: np.ndarray
    n_obs: int
    n_groups: int


def scatter_matrices(X: np.ndarray, y: np.ndarray) -> ScatterMatrices:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be 2-D with one row per label in y")
    classes = np.unique(y)
    Xc = X - X.mean(axis=0)
    total = Xc.T @ Xc
    within = np.zeros_like(total)
    for k in classes:
        Z = X[y == k]
        Z = Z - Z.mean(axis=0)
        within += Z.T @ Z
    return ScatterMatrices(within=within, total=total, n_obs=len(y), n_groups=len(classes))


def _conditional_variance(M: np.ndarray, j: int, S: list[int]) -> float:
    """Variance of feature j in M after partialling out the features in S."""
    if not S:
        return float(M[j, j])
    M_SS = M[np.ix_(S, S)]
    M_Sj = M[S, j]
    return float(M[j, j] - M_Sj @ np.linalg.solve(M_SS, M_Sj))


def wilks_lambda(sc: ScatterMatrices, S: Sequence[int]) -> float:
    S = list(S)
    if not S:
        return 1.0
    _, ld_w = np.linalg.slogdet(sc.within[np.ix_(S, S)])
    _, ld_t = np.linalg.slogdet(sc.total[np.ix_(S, S)])
    return float(np.exp(ld_w - ld_t))


def stepwise_wilks(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    k: int,
    *,
    min_tolerance: float = DEFAULT_MIN_TOLERANCE,
) -> pd.DataFrame:
    """Forward selection of ``k`` features; one row per step.

    Columns: step, feature, wilks_lambda (after entry), partial_lambda,
    F_to_enter, df1, df2, p, tolerance, n_eligible (candidates passing the
    tolerance check at that step), runner_up, runner_up_F.
    """
    names = list(feature_names)
    sc = scatter_matrices(X, y)
    n, g = sc.n_obs, sc.n_groups
    p = len(names)
    if not 0 < k <= p:
        raise ValueError(f"k must be in 1..{p}")

    selected: list[int] = []
    lam = 1.0
    rows = []
    for step in range(1, k + 1):
        q = len(selected)
        df1, df2 = g - 1, n - g - q
        cands = []
        for j in range(p):
            if j in selected:
                continue
            w = _conditional_variance(sc.within, j, selected)
            t = _conditional_variance(sc.total, j, selected)
            tol = w / sc.within[j, j]
            if tol < min_tolerance or t <= 0:
                continue
            partial = w / t
            F = (df2 / df1) * (1.0 - partial) / partial
            cands.append((partial, F, tol, j))
        if not cands:
            break
        cands.sort(key=lambda c: c[0])
        partial, F, tol, j = cands[0]
        selected.append(j)
        lam *= partial
        runner = cands[1] if len(cands) > 1 else None
        rows.append(
            {
                "step": step,
                "feature": names[j],
                "wilks_lambda": lam,
                "partial_lambda": partial,
                "F_to_enter": F,
                "df1": df1,
                "df2": df2,
                "p": float(stats.f.sf(F, df1, df2)),
                "tolerance": tol,
                "n_eligible": len(cands),
                "runner_up": names[runner[3]] if runner else "",
                "runner_up_F": runner[1] if runner else np.nan,
            }
        )

    out = pd.DataFrame(rows)
    # Cross-check the running product against the determinant ratio.
    if len(out):
        direct = wilks_lambda(sc, selected)
        if not np.isclose(direct, out["wilks_lambda"].iloc[-1], rtol=1e-8, atol=1e-12):
            raise AssertionError(
                f"Wilks' lambda mismatch: product {out['wilks_lambda'].iloc[-1]} vs det ratio {direct}"
            )
    return out


def anova_f_ratio(X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> pd.DataFrame:
    """One-way ANOVA F (between- / within-group mean square) and eta squared per feature."""
    sc = scatter_matrices(X, y)
    n, g = sc.n_obs, sc.n_groups
    w = np.diag(sc.within)
    t = np.diag(sc.total)
    b = t - w
    F = (b / (g - 1)) / (w / (n - g))
    out = pd.DataFrame(
        {
            "feature": list(feature_names),
            "F_ratio": F,
            "eta_sq": b / t,
            "df1": g - 1,
            "df2": n - g,
            "p": stats.f.sf(F, g - 1, n - g),
        }
    )
    out = out.sort_values("F_ratio", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out
