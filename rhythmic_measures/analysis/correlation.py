"""Hierarchical reordering of correlation matrices (Ward linkage on 1 − |r| distances)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def cluster_corr(corr_matrix: pd.DataFrame) -> pd.DataFrame:
    dist = 1 - np.abs(corr_matrix.values)
    np.fill_diagonal(dist, 0)
    dist = np.clip(dist, 0, None)
    linkage_matrix = linkage(squareform(dist), method="ward")
    order = leaves_list(linkage_matrix)
    return corr_matrix.iloc[order, order]
