"""Strategy interface for figure artefacts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure


@dataclass(frozen=True)
class FigureExportSpec:
    path_pdf: Path
    path_png: Path | None = None
    bbox_inches: str = "tight"


class ManuscriptFigureStrategy(ABC):
    @abstractmethod
    def build(self) -> Figure:
        raise NotImplementedError

    def save(self, spec: FigureExportSpec) -> None:
        fig = self.build()
        try:
            fig.savefig(spec.path_pdf, format="pdf", bbox_inches=spec.bbox_inches)
            if spec.path_png is not None:
                fig.savefig(spec.path_png, format="png", bbox_inches=spec.bbox_inches)
        finally:
            import matplotlib.pyplot as plt

            plt.close(fig)
