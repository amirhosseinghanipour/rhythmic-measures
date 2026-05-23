"""Save one matplotlib figure per chart."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def panel_slug(label: str) -> str:
    s = label.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_") or "panel"


def save_panel(
    fig: Figure,
    out: Path,
    stem: str,
    *,
    dpi: int = 150,
    formats: tuple[str, ...] = ("png",),
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        path = out / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi)
        written.append(path)
    plt.close(fig)
    return written


def new_panel(figsize: tuple[float, float] = (8, 6)):
    return plt.subplots(figsize=figsize)
