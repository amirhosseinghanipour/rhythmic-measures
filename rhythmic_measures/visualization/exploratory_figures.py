"""Exploratory figures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from rhythmic_measures.domain.corpus import AlignedCorpus
from rhythmic_measures.domain.studies import StudyId
from rhythmic_measures.visualization.figure_strategy import ManuscriptFigureStrategy
from rhythmic_measures.visualization.single_panel import (
    new_panel,
    panel_slug,
    save_panel,
)
from rhythmic_measures.visualization.terminology import AcousticFeatureNomenclature


_GENDER_FACE: dict[str, tuple[float, float, float]] = {
    "f": (0.91, 0.49, 0.75),
    "m": (0.31, 0.64, 0.84),
}


@dataclass
class TalkerStratificationFigure(ManuscriptFigureStrategy):
    corpus: AlignedCorpus
    nomenclature: AcousticFeatureNomenclature
    figure_width_in: float = 14.0
    figure_height_in: float = 7.0
    dpi: int = 200

    def build(self) -> Figure:
        return self._build_panel(StudyId.INTENSITY)[1]

    def save_panels(self, out: Path) -> list[Path]:
        written: list[Path] = []
        for study, _subtitle in self._panels():
            fig = self._build_panel(study)[1]
            stem = f"fig01_talker_stratification_{panel_slug(study.manuscript_label)}"
            written.extend(save_panel(fig, out, stem, dpi=self.dpi))
        return written

    def _panels(self) -> tuple[tuple[StudyId, str], ...]:
        return (
            (
                StudyId.INTENSITY,
                "Single-modality study A — intensity rhythm predictors",
            ),
            (
                StudyId.DURATION,
                "Single-modality study B — durational rhythm predictors",
            ),
            (
                StudyId.MFCC,
                "Single-modality study C — MFCC static, first-delta, and second-delta coefficients",
            ),
        )

    def _build_panel(self, study: StudyId) -> tuple[StudyId, Figure]:
        nom = self.nomenclature
        c = self.corpus
        y = c.speaker_class_ids
        g = c.gender_labels
        counts = pd.Series(y).value_counts().sort_index()
        subtitle = next(s for sid, s in self._panels() if sid == study)

        fig, ax = new_panel((self.figure_width_in, self.figure_height_in))
        bar_colors = []
        for spk_idx in counts.index:
            mask = y == spk_idx
            sex = str(g[mask][0]).strip().lower()
            bar_colors.append(_GENDER_FACE.get(sex, (0.55, 0.55, 0.55)))

        x = np.arange(len(counts))
        ax.bar(x, counts.values, color=bar_colors, edgecolor="0.2", linewidth=0.35)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [c.speaker_index.id_to_code[int(i)] for i in counts.index],
            fontsize=10,
            rotation=45,
            ha="right",
        )
        ax.set_xlabel(nom.talker_axis_label(), fontsize=11)
        ax.set_ylabel(nom.utterance_count_axis_label(), fontsize=11)
        ax.set_title(f"{study.manuscript_label}\n{subtitle}", fontsize=12)
        ax.tick_params(axis="y", labelsize=10)
        legend_els = [
            Patch(facecolor=_GENDER_FACE["f"], edgecolor="0.2", label="Female"),
            Patch(facecolor=_GENDER_FACE["m"], edgecolor="0.2", label="Male"),
        ]
        ax.legend(handles=legend_els, fontsize=10, loc="upper right", frameon=False)
        fig.tight_layout()
        return study, fig


def default_exploratory_output_dir(root: Path | None = None) -> Path:
    if root is not None:
        d = root / "figures_manuscript"
        d.mkdir(parents=True, exist_ok=True)
        return d
    from rhythmic_measures.config.paths import default_quickcheck_output_dir

    return default_quickcheck_output_dir()
