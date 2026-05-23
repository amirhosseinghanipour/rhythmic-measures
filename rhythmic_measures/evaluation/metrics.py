"""Speaker-recognition style metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def macro_averaged_one_vs_rest_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    n_classes = y_score.shape[1]
    eers: list[float] = []
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_score[:, c])
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        eers.append(float((fpr[idx] + fnr[idx]) / 2.0))
    return float(np.mean(eers)) if eers else float("nan")
