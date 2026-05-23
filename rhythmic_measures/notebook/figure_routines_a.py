"""Class balance, densities, nPVI, correlations, feature ranking."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from rhythmic_measures.analysis.correlation import cluster_corr
from rhythmic_measures.analysis.feature_ranking import rank_features
from rhythmic_measures.notebook.workspace import NotebookWorkspace
from rhythmic_measures.visualization.projections import NOTEBOOK_GENDER_PALETTE
from rhythmic_measures.visualization.single_panel import (
    new_panel,
    panel_slug,
    save_panel,
)


def fig01_class_balance(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    for name, (X, y, g) in list(ws.STUDIES.items())[:3]:
        fig, ax = new_panel((8, 4))
        counts = pd.Series(y).value_counts().sort_index()
        g_colors = []
        for spk_idx in counts.index:
            mask = y == spk_idx
            sex = g[mask][0]
            g_colors.append(GENDER_PALETTE.get(sex, "#888"))
        ax.bar(
            range(len(counts)),
            counts.values,
            color=g_colors,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_xlabel("Speaker (PP code)")
        ax.set_ylabel("# utterances")
        ax.set_title(f"{name} — utterance count per speaker")
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(
            [ws.ID_TO_SPEAKER[i] for i in counts.index], fontsize=7, rotation=45
        )
        legend_els = [
            Patch(facecolor=GENDER_PALETTE["f"], label="Female"),
            Patch(facecolor=GENDER_PALETTE["m"], label="Male"),
        ]
        ax.legend(handles=legend_els, fontsize=8)
        fig.tight_layout()
        save_panel(fig, out, f"fig01_class_balance_{panel_slug(name)}")


def fig02_feature_kde(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    key_dur_feats = ["nPVI_V", "nPVI_C", "varcoV", "varcoC", "percentV", "nPVI-Syl"]
    key_int_feats = ["nPVIm", "nPVIp", "varcoM", "varcoP", "rPVIm", "rPVIp"]
    X_dur, X_int = ws.X_dur, ws.X_int
    gender_dur, gender_int = ws.gender_dur, ws.gender_int
    DUR_FEATS, INT_FEATS = ws.DUR_FEATS, ws.INT_FEATS

    for feat in key_dur_feats:
        fig, ax = new_panel((6, 4))
        for sex, color in GENDER_PALETTE.items():
            mask = gender_dur == sex
            sns.kdeplot(
                X_dur[mask, DUR_FEATS.index(feat)],
                ax=ax,
                color=color,
                fill=True,
                alpha=0.35,
                label=sex.upper(),
            )
        ax.set_title(f"Duration — {feat} (by gender)")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_panel(fig, out, f"fig02_kde_duration_{panel_slug(feat)}")

    for feat in key_int_feats:
        fig, ax = new_panel((6, 4))
        for sex, color in GENDER_PALETTE.items():
            mask = gender_int == sex
            sns.kdeplot(
                X_int[mask, INT_FEATS.index(feat)],
                ax=ax,
                color=color,
                fill=True,
                alpha=0.35,
                label=sex.upper(),
            )
        ax.set_title(f"Intensity — {feat} (by gender)")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_panel(fig, out, f"fig02_kde_intensity_{panel_slug(feat)}")


def fig03_nPVI_boxplots(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    X_dur, y_dur, gender_dur = ws.X_dur, ws.y_dur, ws.gender_dur
    DUR_FEATS = ws.DUR_FEATS
    N_SPEAKERS = ws.N_SPEAKERS

    for feat in ["nPVI_V", "nPVI_C"]:
        fig, ax = new_panel((12, 5))
        feat_vals = X_dur[:, DUR_FEATS.index(feat)]
        speaker_ids = y_dur
        data_list = [feat_vals[speaker_ids == spk] for spk in np.unique(speaker_ids)]
        bp = ax.boxplot(
            data_list,
            patch_artist=True,
            notch=True,
            medianprops=dict(color="black", linewidth=2),
        )
        for j, patch in enumerate(bp["boxes"]):
            spk = j
            mask = y_dur == spk
            sex = gender_dur[mask][0]
            patch.set_facecolor(GENDER_PALETTE[sex])
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, N_SPEAKERS + 1))
        ax.set_xticklabels(
            [ws.ID_TO_SPEAKER[i] for i in range(N_SPEAKERS)], rotation=45, fontsize=8
        )
        ax.set_ylabel(feat)
        ax.set_title(f"{feat} per speaker (Pink=F, Blue=M)")
        ax.axhline(
            np.mean(feat_vals),
            color="gray",
            linestyle="--",
            alpha=0.5,
            label="Grand mean",
        )
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_panel(fig, out, f"fig03_npvi_{panel_slug(feat)}")


def fig04_corr_duration(ws: NotebookWorkspace, out: Path) -> None:
    df_dur_feats = pd.DataFrame(ws.X_dur, columns=ws.DUR_FEATS)
    corr_dur_clust = cluster_corr(df_dur_feats.corr())
    fig, ax = new_panel((14, 12))
    mask = np.triu(np.ones_like(corr_dur_clust, dtype=bool))
    sns.heatmap(
        corr_dur_clust,
        mask=mask,
        cmap="RdYlBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=True,
        yticklabels=True,
        linewidths=0.3,
        linecolor="white",
        annot=False,
        ax=ax,
        cbar_kws={"shrink": 0.6},
    )
    ax.tick_params(axis="both", labelsize=7)
    ax.set_title("Duration feature Pearson correlation (hierarchically clustered)")
    fig.tight_layout()
    save_panel(fig, out, "fig04_corr_duration")


def fig05_corr_int_mfcc(ws: NotebookWorkspace, out: Path) -> None:
    df_int_feats = pd.DataFrame(ws.X_int, columns=ws.INT_FEATS)
    df_mfcc_feats = pd.DataFrame(ws.X_mfcc_only, columns=ws.MFCC_ONLY)

    fig, ax = new_panel((10, 8))
    sns.heatmap(
        df_int_feats.corr(),
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.7},
        annot_kws={"size": 8},
    )
    ax.set_title("Intensity feature correlation")
    ax.tick_params(axis="both", labelsize=9)
    fig.tight_layout()
    save_panel(fig, out, "fig05_corr_intensity")

    corr_mfcc_clust = cluster_corr(df_mfcc_feats.corr())
    fig, ax = new_panel((14, 12))
    sns.heatmap(
        corr_mfcc_clust,
        cmap="RdYlBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.2,
        linecolor="white",
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title("MFCC feature correlation (clustered)")
    ax.tick_params(axis="both", labelsize=8)
    fig.tight_layout()
    save_panel(fig, out, "fig05_corr_mfcc")


def fig06_feature_importance(
    ws: NotebookWorkspace, out: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    datasets = [
        ("Duration", ws.X_dur, ws.y_dur, ws.DUR_FEATS, 15),
        ("Intensity", ws.X_int, ws.y_int, ws.INT_FEATS, 10),
        ("MFCC", ws.X_mfcc_only, ws.y_mfcc, ws.MFCC_ONLY, 15),
    ]
    top_entries = []
    for name, X, y, feats, top_n in datasets:
        df_r = rank_features(X, y, feats, top_n)
        top_entries.append((name, df_r))
        fig, ax = new_panel((8, 6))
        mi_vals = df_r["MI"].values
        colors = plt.cm.viridis(mi_vals / mi_vals.max())
        ax.barh(range(len(df_r)), mi_vals[::-1], color=colors[::-1], edgecolor="white")
        ax.set_yticks(range(len(df_r)))
        ax.set_yticklabels(df_r["Feature"].values[::-1], fontsize=8)
        ax.set_xlabel("Mutual information score")
        ax.set_title(f"{name}: top {top_n} features (MI vs speaker ID)")
        fig.tight_layout()
        save_panel(fig, out, f"fig06_mi_ranking_{panel_slug(name)}")
    return top_entries[0][1], top_entries[1][1], top_entries[2][1]
