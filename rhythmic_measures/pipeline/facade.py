"""Application-level orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rhythmic_measures.config.paths import CorpusFileLayout, default_data_root
from rhythmic_measures.data.repository import CsvCorpusRepository
from rhythmic_measures.domain.corpus import AlignedCorpus
from rhythmic_measures.domain.studies import StudyId
from rhythmic_measures.features.bundle import FeatureColumnBundle
from rhythmic_measures.studies.matrix_factory import (
    StudyMatrixBundle,
    StudyMatrixFactory,
)
from rhythmic_measures.visualization.exploratory_figures import (
    TalkerStratificationFigure,
    default_exploratory_output_dir,
)
from rhythmic_measures.visualization.figure_strategy import FigureExportSpec
from rhythmic_measures.visualization.publication_style import (
    DEFAULT_THEME,
    ManuscriptFigureTheme,
)
from rhythmic_measures.visualization.terminology import AcousticFeatureNomenclature


@dataclass
class CorpusAnalysisApplication:
    data_root: Path | None = None
    theme: ManuscriptFigureTheme = DEFAULT_THEME
    nomenclature: AcousticFeatureNomenclature | None = None

    def __post_init__(self) -> None:
        self._root = (self.data_root or default_data_root()).resolve()
        self._layout = CorpusFileLayout.from_root(self._root)
        if self.nomenclature is None:
            object.__setattr__(self, "nomenclature", AcousticFeatureNomenclature())

    def load_corpus(self) -> AlignedCorpus:
        repo = CsvCorpusRepository(self._layout)
        return repo.load_aligned()

    def feature_columns(self, corpus: AlignedCorpus) -> FeatureColumnBundle:
        return FeatureColumnBundle.from_frames(
            corpus.duration_frame,
            corpus.intensity_frame,
            corpus.mfcc_frame,
        )

    def study_matrices(
        self, corpus: AlignedCorpus, columns: FeatureColumnBundle
    ) -> dict[StudyId, StudyMatrixBundle]:
        factory = StudyMatrixFactory(corpus, columns)
        return factory.build_all()

    def run_inventory_report(self) -> str:
        corpus = self.load_corpus()
        cols = self.feature_columns(corpus)
        studies = self.study_matrices(corpus, cols)
        lines = [
            "Corpus inventory",
            "--------------",
            f"Utterances (aligned rows): {corpus.n_utterances}",
            f"Talkers: {corpus.speaker_index.n_speakers}",
            f"Duration predictors (n={len(cols.duration_predictors)})",
            f"Intensity rhythm predictors (n={len(cols.intensity_predictors)})",
            f"MFCC static + delta + delta-delta predictors in MFCC export "
            f"(n={len(cols.mfcc_static_and_deltas)})",
            f"MFCC-only block (excludes duplicated intensity columns) (n={len(cols.mfcc_only_predictors)})",
            "",
            "Study matrices (feature dimensionality)",
            "--------------------------------------",
        ]
        for sid, bundle in studies.items():
            X = bundle.design_matrix
            lines.append(
                f"  {sid.value}: n={X.shape[0]}, p={X.shape[1]} | {sid.manuscript_label}"
            )
        bal = np.bincount(corpus.speaker_class_ids)
        lines.extend(
            [
                "",
                "Talker-wise utterance totals (min / max)",
                "----------------------------------------",
                f"  {bal.min()} / {bal.max()}",
            ]
        )
        return "\n".join(lines)

    def export_talker_stratification_figure(
        self, output_dir: Path | None = None
    ) -> Path:
        self.theme.apply()
        corpus = self.load_corpus()
        fig_dir = output_dir or default_exploratory_output_dir()
        written = TalkerStratificationFigure(
            corpus=corpus, nomenclature=self.nomenclature
        ).save_panels(fig_dir)
        return (
            written[0]
            if written
            else fig_dir / "fig01_talker_stratification_intensity_rhythm.png"
        )

    def demographic_table_per_talker(self) -> pd.DataFrame:
        corpus = self.load_corpus()
        codes = [
            corpus.speaker_index.id_to_code[i]
            for i in range(corpus.speaker_index.n_speakers)
        ]
        rows = []
        y = corpus.speaker_class_ids
        g = corpus.gender_labels
        for i, code in enumerate(codes):
            mask = y == i
            n = int(mask.sum())
            sex = str(g[mask][0])
            rows.append({"talker_code": code, "n_utterances": n, "sex": sex})
        return pd.DataFrame(rows).sort_values("talker_code").reset_index(drop=True)
