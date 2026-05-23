"""Mutual-information and F-score ranking with collinearity pruning for feature selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler


def rank_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    top_n: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    mi = mutual_info_classif(Xs, y, random_state=random_state)
    f_scores, _ = f_classif(Xs, y)
    f_scores = np.nan_to_num(f_scores)
    df_rank = pd.DataFrame(
        {
            "Feature": list(feature_names),
            "MI": mi,
            "F_score": f_scores,
            "MI_rank": pd.Series(mi).rank(ascending=False).values,
            "F_rank": pd.Series(f_scores).rank(ascending=False).values,
        }
    )
    df_rank["Avg_rank"] = (df_rank["MI_rank"] + df_rank["F_rank"]) / 2
    return df_rank.sort_values("Avg_rank").head(top_n)


def remove_high_corr(
    X: np.ndarray,
    feature_names: Sequence[str],
    threshold: float = 0.90,
) -> tuple[np.ndarray, list[str], list[str]]:
    df = pd.DataFrame(X, columns=list(feature_names))
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    remaining = [f for f in feature_names if f not in to_drop]
    return df[remaining].values, remaining, to_drop
