"""Conventions for two-dimensional embeddings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.lines import Line2D


def default_speaker_palette(n_speakers: int = 24):
    return sns.color_palette("tab20", max(n_speakers, 24))


NOTEBOOK_GENDER_PALETTE = {"f": "#E97FC3", "m": "#4FA3D6"}


def plot_2d_projection(
    X_2d: np.ndarray,
    y: np.ndarray,
    gender: np.ndarray,
    title: str,
    ax: Axes,
    palette: Sequence | None = None,
) -> None:
    if palette is None:
        palette = default_speaker_palette(len(np.unique(y)))
    markers = {"f": "o", "m": "^"}
    for spk in np.unique(y):
        mask = y == spk
        for sex, mk in markers.items():
            sub = mask & (gender == sex)
            if sub.sum() == 0:
                continue
            ax.scatter(
                X_2d[sub, 0],
                X_2d[sub, 1],
                c=[palette[int(spk) % len(palette)]],
                marker=mk,
                s=8,
                alpha=0.55,
                linewidths=0,
            )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    handles = [
        Line2D([0], [0], marker="o", color="gray", linestyle="None", label="Female"),
        Line2D([0], [0], marker="^", color="gray", linestyle="None", label="Male"),
    ]
    ax.legend(handles=handles, fontsize=7, loc="best")
