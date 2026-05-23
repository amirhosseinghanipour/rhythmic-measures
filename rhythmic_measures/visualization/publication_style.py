"""Matplotlib configuration aligned with print-journal requirements."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl


@dataclass(frozen=True)
class ManuscriptFigureTheme:
    font_family_serif: tuple[str, ...] = (
        "DejaVu Serif",
        "Times New Roman",
        "Nimbus Roman",
        "serif",
    )
    font_size_axis: float = 10.0
    font_size_subpanel_title: float = 11.0
    font_size_figure_title: float = 12.0
    figure_dpi: int = 300
    use_tex: bool = False

    def apply(self) -> None:
        mpl.rcParams.update(
            {
                "figure.dpi": self.figure_dpi,
                "savefig.dpi": self.figure_dpi,
                "font.family": "serif",
                "font.serif": list(self.font_family_serif),
                "axes.labelsize": self.font_size_axis,
                "axes.titlesize": self.font_size_subpanel_title,
                "figure.titlesize": self.font_size_figure_title,
                "xtick.labelsize": self.font_size_axis - 0.5,
                "ytick.labelsize": self.font_size_axis - 0.5,
                "legend.fontsize": self.font_size_axis - 0.5,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "text.usetex": self.use_tex,
            }
        )


DEFAULT_THEME = ManuscriptFigureTheme()
