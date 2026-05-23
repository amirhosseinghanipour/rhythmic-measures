"""Execute the full analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from rhythmic_measures.analysis.feature_ranking import remove_high_corr
from rhythmic_measures.ml.benchmark import run_sklearn_benchmark
from rhythmic_measures.ml.classifier_bank import build_notebook_classifiers
from rhythmic_measures.notebook.figure_routines_a import (
    fig01_class_balance,
    fig02_feature_kde,
    fig03_nPVI_boxplots,
    fig04_corr_duration,
    fig05_corr_int_mfcc,
    fig06_feature_importance,
)
from rhythmic_measures.notebook.figure_routines_b import (
    fig07_pca_all,
    fig08_pca_scree,
    fig09_tsne_all,
    fig10_tsne_gender,
    fig11_umap_all,
    fig12_acc_by_study,
    fig13_heatmap_results,
    fig14_feature_accumulation,
    fig15_confusion_matrices,
    fig16_per_speaker_acc,
    fig17_rf_importance,
    fig18_lda,
    fig19_dnn_curves,
    fig20_rhythm_typology,
    fig21_pvi_violins,
    fig22_intensity_rhythm,
    fig23_anova,
    fig24_radar,
    fig25_final_summary,
    compute_tsne_embeddings,
    log_final_table,
    log_kruskal,
    log_mannwhitney,
)
from rhythmic_measures.notebook.workspace import (
    NotebookWorkspace,
    build_notebook_workspace,
)
from rhythmic_measures.config.reproducibility import configure_reproducibility
from rhythmic_measures.pipeline.facade import CorpusAnalysisApplication


@dataclass
class NotebookParityRunner:
    data_root: Path | None = None
    output_dir: Path = field(default_factory=lambda: Path("notebook_parity_output"))
    run_tsne: bool = True
    run_umap: bool = True
    run_dnn_cv: bool = True
    run_ml_benchmark: bool = True
    skip_figures: bool = False

    def load_workspace(self) -> NotebookWorkspace:
        app = CorpusAnalysisApplication(self.data_root)
        corpus = app.load_corpus()
        cols = app.feature_columns(corpus)
        return build_notebook_workspace(corpus, cols)

    def run(self, log=print) -> None:
        configure_reproducibility()
        out = Path(self.output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)

        log("Loading corpus...")
        ws = self.load_workspace()

        if not self.skip_figures:
            log("Figures 01-03 (EDA)...")
            fig01_class_balance(ws, out)
            fig02_feature_kde(ws, out)
            fig03_nPVI_boxplots(ws, out)
            log("Figures 04-05 (correlation)...")
            fig04_corr_duration(ws, out)
            fig05_corr_int_mfcc(ws, out)
            log("Figure 06 (MI ranking) ...")
            top_dur, top_int, top_mfcc = fig06_feature_importance(ws, out)

            _, _, dur_dropped = remove_high_corr(ws.X_dur, ws.DUR_FEATS, 0.90)
            _, _, int_dropped = remove_high_corr(ws.X_int, ws.INT_FEATS, 0.90)
            _, _, mfcc_dropped = remove_high_corr(ws.X_mfcc_only, ws.MFCC_ONLY, 0.90)
            log(
                f"Collinearity pruning: duration dropped {len(dur_dropped)}, "
                f"intensity {len(int_dropped)}, mfcc {len(mfcc_dropped)}"
            )
        else:
            from rhythmic_measures.analysis.feature_ranking import rank_features

            top_dur = rank_features(ws.X_dur, ws.y_dur, ws.DUR_FEATS, 20)
            top_int = rank_features(ws.X_int, ws.y_int, ws.INT_FEATS, 10)
            top_mfcc = rank_features(ws.X_mfcc_only, ws.y_mfcc, ws.MFCC_ONLY, 20)

        if not self.skip_figures:
            log("Figures 07-08 (PCA)...")
            fig07_pca_all(ws, out)
            fig08_pca_scree(ws, out)

            if self.run_tsne:
                log("t-SNE (may take several minutes)...")
                tsne_embeddings = compute_tsne_embeddings(ws)
                fig09_tsne_all(ws, out, tsne_embeddings)
                fig10_tsne_gender(ws, out, tsne_embeddings)
            else:
                log("Skipping t-SNE.")

            if self.run_umap:
                log("UMAP...")
                fig11_umap_all(ws, out)
            else:
                log("Skipping UMAP.")

        results: dict = {}
        study_eer: dict = {}
        df_results = pd.DataFrame()
        classifiers: dict = {}

        if self.run_ml_benchmark:
            log(
                'Building classifiers (install: pip install -e ".[full]" for XGBoost/LightGBM)...'
            )
            classifiers = build_notebook_classifiers()
            results, study_eer, df_results = run_sklearn_benchmark(
                ws,
                classifiers,
                run_dnn=self.run_dnn_cv,
                log=log,
            )
        else:
            log("Skipping ML benchmark.")
            if not self.skip_figures:
                try:
                    classifiers = build_notebook_classifiers()
                except ImportError:
                    classifiers = {}

        dnn_in_results = bool(results) and "DNN" in next(iter(results.values()))

        if not self.skip_figures and results:
            log("Figures 12-14 (results)...")
            fig12_acc_by_study(ws, out, results, classifiers, dnn_in_results)
            fig13_heatmap_results(ws, out, df_results)
            fig14_feature_accumulation(ws, out, results)
            log("Figures 15-18...")
            fig15_confusion_matrices(ws, out)
            fig16_per_speaker_acc(ws, out)
            fig17_rf_importance(ws, out)
            fig18_lda(ws, out)
            if self.run_dnn_cv:
                log("Figure 19 (DNN training curves; long)...")
                fig19_dnn_curves(ws, out)

        if not self.skip_figures:
            log("Figures 20-23 (typology & stats)...")
            fig20_rhythm_typology(ws, out)
            fig21_pvi_violins(ws, out)
            fig22_intensity_rhythm(ws, out)
            fig23_anova(ws, out)
            log_mannwhitney(ws, log)
            log_kruskal(ws, log)

        if not self.skip_figures and results:
            log_final_table(ws, results, study_eer, log)
            fig24_radar(ws, out, results)
        if not self.skip_figures and results and classifiers:
            fig25_final_summary(ws, out, results, classifiers)

        if results and not df_results.empty:
            df_results.to_csv(out / "results_summary.csv", index=False)
            log("Exported results_summary.csv")
        top_dur.to_csv(out / "selected_features_duration.csv", index=False)
        top_int.to_csv(out / "selected_features_intensity.csv", index=False)
        top_mfcc.to_csv(out / "selected_features_mfcc.csv", index=False)
        log(f"Done. Outputs in {out}")
