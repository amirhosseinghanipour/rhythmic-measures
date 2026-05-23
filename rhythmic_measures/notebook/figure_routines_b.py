"""Dimensionality reduction, ML summaries, typology, statistics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import rhythmic_measures.ml.torch_speaker_dnn as torch_mod
from rhythmic_measures.evaluation.sklearn_helpers import get_cv_predictions, make_tsne
from rhythmic_measures.ml.classifier_bank import build_xgboost_eer_classifier
from rhythmic_measures.notebook.workspace import NotebookWorkspace
from rhythmic_measures.visualization.projections import (
    NOTEBOOK_GENDER_PALETTE,
    default_speaker_palette,
    plot_2d_projection,
)
from rhythmic_measures.visualization.single_panel import (
    new_panel,
    panel_slug,
    save_panel,
)


def fig07_pca_all(ws: NotebookWorkspace, out: Path) -> None:
    PALETTE = default_speaker_palette(ws.N_SPEAKERS)
    for study_name, (X, y, g) in ws.STUDIES.items():
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(Xs)
        ev = pca.explained_variance_ratio_
        fig, ax = new_panel((8, 7))
        plot_2d_projection(
            X_pca,
            y,
            g,
            f"{study_name} — PCA (PC1={ev[0] * 100:.1f}%, PC2={ev[1] * 100:.1f}%)",
            ax,
            palette=PALETTE,
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig07_pca_{panel_slug(study_name)}")


def fig08_pca_scree(ws: NotebookWorkspace, out: Path) -> None:
    for study_name, (X, y, g) in [
        ("Duration", ws.STUDIES["Duration"]),
        ("MFCC", ws.STUDIES["MFCC"]),
        ("All", ws.STUDIES["All"]),
    ]:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        pca_full = PCA(random_state=42).fit(Xs)
        ev = pca_full.explained_variance_ratio_
        cumev = np.cumsum(ev)
        n = min(30, len(ev))
        fig, ax = new_panel((8, 5))
        ax.bar(
            range(1, n + 1),
            ev[:n] * 100,
            alpha=0.6,
            color="steelblue",
            label="Per-component",
        )
        ax2 = ax.twinx()
        ax2.plot(
            range(1, n + 1), cumev[:n] * 100, "r-o", markersize=3, label="Cumulative"
        )
        ax2.axhline(90, color="gray", linestyle="--", alpha=0.5)
        ax2.set_ylabel("Cumulative %", color="red")
        ax2.tick_params(axis="y", colors="red")
        n90 = int(np.searchsorted(cumev, 0.90) + 1)
        ax.set_title(f"{study_name} — PCA scree ({n90} PCs for 90% variance)")
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance %")
        fig.tight_layout()
        save_panel(fig, out, f"fig08_pca_scree_{panel_slug(study_name)}")


def compute_tsne_embeddings(ws: NotebookWorkspace) -> dict[str, np.ndarray]:
    tsne_embeddings: dict[str, np.ndarray] = {}
    for study_name, (X, y, g) in ws.STUDIES.items():
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        n_pca = min(50, Xs.shape[1])
        Xs_pca = PCA(n_components=n_pca, random_state=42).fit_transform(Xs)
        tsne = make_tsne(
            n_components=2,
            perplexity=40,
            random_state=42,
            learning_rate="auto",
            init="pca",
        )
        tsne_embeddings[study_name] = tsne.fit_transform(Xs_pca)
    return tsne_embeddings


def fig09_tsne_all(
    ws: NotebookWorkspace, out: Path, tsne_embeddings: dict[str, np.ndarray]
) -> None:
    PALETTE = default_speaker_palette(ws.N_SPEAKERS)
    for study_name, (X, y, g) in ws.STUDIES.items():
        fig, ax = new_panel((8, 7))
        embed = tsne_embeddings[study_name]
        plot_2d_projection(
            embed, y, g, f"{study_name} — t-SNE (perplexity=40)", ax, palette=PALETTE
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig09_tsne_{panel_slug(study_name)}")


def fig10_tsne_gender(
    ws: NotebookWorkspace, out: Path, tsne_embeddings: dict[str, np.ndarray]
) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    for sname in ["Duration", "MFCC", "All"]:
        X, y, g = ws.STUDIES[sname]
        embed = tsne_embeddings[sname]
        fig, ax = new_panel((8, 6))
        for sex, color in GENDER_PALETTE.items():
            mask = g == sex
            ax.scatter(
                embed[mask, 0],
                embed[mask, 1],
                c=color,
                s=8,
                alpha=0.5,
                label=sex.upper(),
            )
        ax.set_title(f"{sname} — t-SNE coloured by gender")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=9)
        fig.tight_layout()
        save_panel(fig, out, f"fig10_tsne_gender_{panel_slug(sname)}")


def fig11_umap_all(ws: NotebookWorkspace, out: Path) -> None:
    try:
        import umap
    except ImportError:
        return
    PALETTE = default_speaker_palette(ws.N_SPEAKERS)
    for study_name, (X, y, g) in ws.STUDIES.items():
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.1,
            random_state=42,
            n_jobs=1,
        )
        embed = reducer.fit_transform(Xs)
        fig, ax = new_panel((8, 7))
        plot_2d_projection(
            embed, y, g, f"{study_name} — UMAP (n_neighbors=30)", ax, palette=PALETTE
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig11_umap_{panel_slug(study_name)}")


def fig12_acc_by_study(
    ws: NotebookWorkspace,
    out: Path,
    results: dict,
    classifiers: dict,
    dnn_in_results: bool,
) -> None:
    studies_list = list(ws.STUDIES.keys())
    clf_names = list(classifiers.keys()) + (["DNN"] if dnn_in_results else [])
    fig, ax = new_panel((14, 7))
    x = np.arange(len(studies_list))
    width = 0.07
    clf_colors = plt.cm.tab10(np.linspace(0, 1, len(clf_names)))
    for i, clf_name in enumerate(clf_names):
        accs = [results[s].get(clf_name, {}).get("ACC", 0) for s in studies_list]
        offset = (i - len(clf_names) / 2) * width + width / 2
        ax.bar(
            x + offset,
            accs,
            width,
            label=clf_name,
            color=clf_colors[i],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(studies_list, fontsize=10)
    ax.set_ylabel("Accuracy (10-fold CV)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Speaker identification accuracy — all studies × classifiers")
    ax.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
    ax.axhline(1 / 24, color="red", linestyle="--", alpha=0.4, label="Chance (1/24)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    fig.tight_layout()
    save_panel(fig, out, "fig12_acc_by_study_clf")


def fig13_heatmap_results(
    ws: NotebookWorkspace, out: Path, df_results: pd.DataFrame
) -> None:
    pivot = df_results.pivot(index="Classifier", columns="Study", values="ACC")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = new_panel((12, 7))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Accuracy", "shrink": 0.7},
        annot_kws={"size": 9},
    )
    ax.set_title("Classifier × study accuracy heatmap (10-fold CV)")
    ax.set_xlabel("Feature study")
    ax.set_ylabel("Classifier")
    fig.tight_layout()
    save_panel(fig, out, "fig13_heatmap_results")


def fig14_feature_accumulation(ws: NotebookWorkspace, out: Path, results: dict) -> None:
    progression = [
        "Intensity",
        "Duration",
        "MFCC",
        "Int+Dur",
        "Int+MFCC",
        "Dur+MFCC",
        "All",
    ]
    top_clfs = ["SVM-RBF", "RandomForest", "XGBoost", "LightGBM", "DNN"]
    clf_line_colors = ["#E74C3C", "#2ECC71", "#3498DB", "#9B59B6", "#F39C12"]
    for metric, ylabel in [("ACC", "Accuracy"), ("UAR", "UAR (balanced accuracy)")]:
        fig, ax = new_panel((10, 6))
        for clf_name, color in zip(top_clfs, clf_line_colors):
            vals = [
                results[s].get(clf_name, {}).get(metric, np.nan) for s in progression
            ]
            ax.plot(
                range(len(progression)),
                vals,
                marker="o",
                label=clf_name,
                color=color,
                linewidth=2,
                markersize=7,
            )
        ax.set_xticks(range(len(progression)))
        ax.set_xticklabels(progression, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} across feature accumulation studies")
        ax.axhline(1 / 24, color="gray", linestyle=":", alpha=0.5, label="Chance")
        ax.legend(fontsize=8)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        fig.tight_layout()
        save_panel(fig, out, f"fig14_feature_accumulation_{metric.lower()}")


def plot_confusion_matrix_custom(
    y_true, y_pred, title: str, ax, id_to_speaker: dict, n_classes: int
):
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted speaker")
    ax.set_ylabel("True speaker")
    spk_labels = [id_to_speaker[i] for i in range(n_classes)]
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(spk_labels, rotation=90, fontsize=6)
    ax.set_yticklabels(spk_labels, fontsize=6)
    plt.colorbar(im, ax=ax, shrink=0.6)
    return cm_norm


def fig15_confusion_matrices(ws: NotebookWorkspace, out: Path) -> None:
    best_clf = build_xgboost_eer_classifier()
    for study_name, (X, y, g) in ws.STUDIES.items():
        y_true, y_pred = get_cv_predictions(X, y, best_clf)
        acc = accuracy_score(y_true, y_pred)
        fig, ax = new_panel((10, 9))
        plot_confusion_matrix_custom(
            y_true,
            y_pred,
            f"{study_name} — XGBoost confusion (ACC={acc:.3f})",
            ax,
            ws.ID_TO_SPEAKER,
            ws.N_SPEAKERS,
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig15_confusion_{panel_slug(study_name)}")


def fig16_per_speaker_acc(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    best_clf = build_xgboost_eer_classifier()
    for study_name, (X, y, g) in ws.STUDIES.items():
        fig, ax = new_panel((12, 5))
        y_true, y_pred = get_cv_predictions(X, y, best_clf)
        spk_order = sorted(np.unique(y))
        per_spk = []
        bar_colors = []
        for spk in spk_order:
            mask = y_true == spk
            per_spk.append(accuracy_score(y_true[mask], y_pred[mask]))
            sex = g[y == spk][0]
            bar_colors.append(GENDER_PALETTE.get(sex, "#888"))
        ax.bar(range(len(per_spk)), per_spk, color=bar_colors, alpha=0.8)
        ax.axhline(
            np.mean(per_spk),
            color="black",
            linestyle="--",
            alpha=0.6,
            label=f"Mean={np.mean(per_spk):.2f}",
        )
        ax.set_xticks(range(len(per_spk)))
        ax.set_xticklabels(
            [ws.ID_TO_SPEAKER[s] for s in spk_order], rotation=45, fontsize=7
        )
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{study_name} — per-speaker accuracy (XGBoost)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_panel(fig, out, f"fig16_per_speaker_acc_{panel_slug(study_name)}")


def fig17_rf_importance(ws: NotebookWorkspace, out: Path) -> None:
    feature_name_map = {
        "Intensity": (ws.X_int, ws.INT_FEATS),
        "Duration": (ws.X_dur, ws.DUR_FEATS),
        "MFCC": (ws.X_mfcc_only, ws.MFCC_ONLY),
    }
    for sname, (X_feat, feat_names) in feature_name_map.items():
        y_this = ws.STUDIES[sname][1]
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_feat)
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(Xs, y_this)
        importances = rf.feature_importances_
        n_show = min(20, len(feat_names))
        top_idx = np.argsort(importances)[::-1][:n_show]
        top_names = [feat_names[i] for i in top_idx]
        top_vals = importances[top_idx]
        colors = plt.cm.plasma(top_vals / top_vals.max())
        fig, ax = new_panel((8, 7))
        ax.barh(range(n_show), top_vals[::-1], color=colors[::-1], edgecolor="white")
        ax.set_yticks(range(n_show))
        ax.set_yticklabels(top_names[::-1], fontsize=8)
        ax.set_xlabel("Gini importance")
        ax.set_title(f"{sname} — random forest top {n_show} features")
        fig.tight_layout()
        save_panel(fig, out, f"fig17_rf_importance_{panel_slug(sname)}")


def fig18_lda(ws: NotebookWorkspace, out: Path) -> None:
    PALETTE = default_speaker_palette(ws.N_SPEAKERS)
    feature_name_map = {
        "Intensity": (ws.X_int, ws.INT_FEATS),
        "Duration": (ws.X_dur, ws.DUR_FEATS),
        "MFCC": (ws.X_mfcc_only, ws.MFCC_ONLY),
    }
    for sname, (X_feat, feat_names) in feature_name_map.items():
        y_this = ws.STUDIES[sname][1]
        g_this = ws.STUDIES[sname][2]
        scaler = StandardScaler()
        X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(
            scaler.fit_transform(X_feat), y_this
        )
        fig, ax = new_panel((8, 7))
        plot_2d_projection(
            X_lda, y_this, g_this, f"{sname} — LDA (2 components)", ax, palette=PALETTE
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig18_lda_{panel_slug(sname)}")


def fig19_dnn_curves(ws: NotebookWorkspace, out: Path) -> None:
    if not torch_mod.HAS_TORCH:
        return
    device = torch_mod.get_torch_device()
    X_all_scaled = ws.X_all.astype(np.float32)
    y_all = ws.y_mfcc
    scaler_all = StandardScaler()
    X_tr, X_vl, y_tr, y_vl = train_test_split(
        X_all_scaled, y_all, test_size=0.2, stratify=y_all, random_state=42
    )
    X_tr_s = scaler_all.fit_transform(X_tr).astype(np.float32)
    X_vl_s = scaler_all.transform(X_vl).astype(np.float32)
    _, dnn_hist = torch_mod.train_dnn_with_history(
        X_tr_s,
        y_tr,
        X_vl_s,
        y_vl,
        input_dim=ws.X_all.shape[1],
        n_classes=ws.N_SPEAKERS,
        epochs=100,
        lr=1e-3,
        device=device,
    )
    epochs_ax = range(1, len(dnn_hist["train_loss"]) + 1)

    fig, ax = new_panel((8, 5))
    ax.plot(epochs_ax, dnn_hist["train_loss"], color="#E74C3C", linewidth=2)
    ax.set_title("DNN training loss (all features)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    fig.tight_layout()
    save_panel(fig, out, "fig19_dnn_train_loss_all")

    fig, ax = new_panel((8, 5))
    ax.plot(
        epochs_ax,
        [v * 100 for v in dnn_hist["val_acc"]],
        color="#2ECC71",
        linewidth=2,
        label="ACC",
    )
    ax.plot(
        epochs_ax,
        [v * 100 for v in dnn_hist["val_uar"]],
        color="#3498DB",
        linewidth=2,
        label="UAR",
        linestyle="--",
    )
    ax.set_title("DNN validation ACC & UAR (all features)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("%")
    ax.legend()
    fig.tight_layout()
    save_panel(fig, out, "fig19_dnn_val_metrics_all")

    for sname, (X, y, g) in ws.STUDIES.items():
        sc = StandardScaler()
        Xtr_, Xvl_, ytr_, yvl_ = train_test_split(
            X.astype(np.float32), y, test_size=0.2, stratify=y, random_state=42
        )
        _, hist_s = torch_mod.train_dnn_with_history(
            sc.fit_transform(Xtr_).astype(np.float32),
            ytr_,
            sc.transform(Xvl_).astype(np.float32),
            yvl_,
            input_dim=X.shape[1],
            n_classes=ws.N_SPEAKERS,
            epochs=60,
            device=device,
        )
        fig, ax = new_panel((8, 5))
        ax.plot(
            range(1, len(hist_s["val_acc"]) + 1),
            [v * 100 for v in hist_s["val_acc"]],
            linewidth=2,
        )
        ax.set_title(f"{sname} — DNN validation accuracy (60 epochs)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy %")
        fig.tight_layout()
        save_panel(fig, out, f"fig19_dnn_val_acc_{panel_slug(sname)}")


def fig20_rhythm_typology(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    X_dur, y_dur, gender_dur = ws.X_dur, ws.y_dur, ws.gender_dur
    DUR_FEATS = ws.DUR_FEATS
    percentV_idx = DUR_FEATS.index("percentV")
    varcoC_idx = DUR_FEATS.index("varcoC")
    nPVI_V_idx = DUR_FEATS.index("nPVI_V")
    nPVI_C_idx = DUR_FEATS.index("nPVI_C")
    spk_ids = np.unique(y_dur)
    spk_percentV = [X_dur[y_dur == s, percentV_idx].mean() for s in spk_ids]
    spk_varcoC = [X_dur[y_dur == s, varcoC_idx].mean() for s in spk_ids]
    spk_nPVI_V = [X_dur[y_dur == s, nPVI_V_idx].mean() for s in spk_ids]
    spk_nPVI_C = [X_dur[y_dur == s, nPVI_C_idx].mean() for s in spk_ids]
    spk_genders = [gender_dur[y_dur == s][0] for s in spk_ids]

    fig, ax = new_panel((9, 7))
    for s, (pv, vc, sx) in zip(spk_ids, zip(spk_percentV, spk_varcoC, spk_genders)):
        ax.scatter(
            pv,
            vc,
            c=GENDER_PALETTE[sx],
            s=120,
            zorder=5,
            edgecolors="white",
            linewidths=1.5,
        )
        ax.annotate(
            ws.ID_TO_SPEAKER[int(s)],
            (pv, vc),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            alpha=0.8,
        )
    for lang, pos, color_lang in [
        ("English\n(stress)", (42, 55), "#3498DB"),
        ("French\n(syllable)", (47, 36), "#E74C3C"),
        ("Spanish\n(syllable)", (48, 30), "#E67E22"),
    ]:
        ax.scatter(*pos, marker="*", s=300, color=color_lang, zorder=4, label=lang)
        ax.annotate(
            lang,
            pos,
            textcoords="offset points",
            xytext=(6, 0),
            fontsize=8,
            color=color_lang,
        )
    ax.set_xlabel("%V (vocalic proportion)")
    ax.set_ylabel("VarcoC (consonantal variability)")
    ax.set_title("Persian speakers in Ramus rhythm space (%V × VarcoC)")
    leg_els = [
        Patch(facecolor=GENDER_PALETTE["f"], label="Female"),
        Patch(facecolor=GENDER_PALETTE["m"], label="Male"),
    ]
    ax.legend(
        handles=leg_els
        + [
            Line2D(
                [0],
                [0],
                marker="*",
                color="gray",
                linestyle="None",
                label="Reference langs",
                markersize=12,
            )
        ],
        fontsize=8,
    )
    fig.tight_layout()
    save_panel(fig, out, "fig20_rhythm_typology_percentv_varcoc")

    fig, ax = new_panel((9, 7))
    for s, (pv, nc, sx) in zip(spk_ids, zip(spk_nPVI_V, spk_nPVI_C, spk_genders)):
        ax.scatter(
            pv,
            nc,
            c=GENDER_PALETTE[sx],
            s=120,
            zorder=5,
            edgecolors="white",
            linewidths=1.5,
        )
        ax.annotate(
            ws.ID_TO_SPEAKER[int(s)],
            (pv, nc),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            alpha=0.8,
        )
    ax.set_xlabel("nPVI-V")
    ax.set_ylabel("nPVI-C")
    ax.set_title("Persian speakers in Grabe & Low rhythm space (nPVI-V × nPVI-C)")
    ax.legend(handles=leg_els, fontsize=8)
    fig.tight_layout()
    save_panel(fig, out, "fig20_rhythm_typology_npvi")


def fig21_pvi_violins(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    X_dur, y_dur = ws.X_dur, ws.y_dur
    DUR_FEATS = ws.DUR_FEATS
    spk_ids = np.unique(y_dur)
    spk_genders = [ws.gender_dur[y_dur == s][0] for s in spk_ids]
    for feat in ["nPVI_V", "nPVI_C", "nPVI-Syl", "rPVI_V", "rPVI_C", "rPVI-Syl"]:
        feat_idx = DUR_FEATS.index(feat)
        all_vals = X_dur[:, feat_idx]
        data_list = [X_dur[y_dur == s, feat_idx] for s in spk_ids]
        fig, ax = new_panel((12, 5))
        parts = ax.violinplot(
            data_list, positions=range(len(spk_ids)), showmeans=True, showmedians=False
        )
        for pc, sx in zip(parts["bodies"], spk_genders):
            pc.set_facecolor(GENDER_PALETTE[sx])
            pc.set_alpha(0.65)
        ax.set_xticks(range(len(spk_ids)))
        ax.set_xticklabels(
            [ws.ID_TO_SPEAKER[s] for s in spk_ids], rotation=45, fontsize=7
        )
        ax.set_title(f"{feat} — per-speaker violin plot")
        ax.set_ylabel("Value")
        ax.axhline(
            np.mean(all_vals), color="black", linestyle="--", alpha=0.5, linewidth=1
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig21_pvi_violin_{panel_slug(feat)}")


def fig22_intensity_rhythm(ws: NotebookWorkspace, out: Path) -> None:
    GENDER_PALETTE = NOTEBOOK_GENDER_PALETTE
    X_int, y_int = ws.X_int, ws.y_int
    INT_FEATS = ws.INT_FEATS
    spk_ids = np.unique(ws.y_dur)
    spk_genders = [ws.gender_dur[ws.y_dur == s][0] for s in spk_ids]
    for feat_m, feat_p, label in [
        ("rPVIm", "rPVIp", "rPVI"),
        ("nPVIm", "nPVIp", "nPVI"),
    ]:
        fig, ax = new_panel((8, 6))
        m_vals = X_int[:, INT_FEATS.index(feat_m)]
        p_vals = X_int[:, INT_FEATS.index(feat_p)]
        for s, sx in zip(spk_ids, spk_genders):
            mask = y_int == s
            ax.scatter(
                m_vals[mask].mean(),
                p_vals[mask].mean(),
                c=GENDER_PALETTE[sx],
                s=100,
                edgecolors="white",
                linewidths=1.5,
                zorder=5,
            )
        slope, intercept, r, p_val, _ = stats.linregress(m_vals, p_vals)
        x_fit = np.linspace(m_vals.min(), m_vals.max(), 100)
        ax.plot(
            x_fit,
            slope * x_fit + intercept,
            "k--",
            alpha=0.6,
            label=f"r={r:.2f}, p={p_val:.3f}",
        )
        ax.set_xlabel(f"{label} mean intensity")
        ax.set_ylabel(f"{label} peak intensity")
        ax.set_title(f"{label}: mean vs peak intensity rhythm")
        legend_els = [
            Patch(facecolor=GENDER_PALETTE["f"], label="Female"),
            Patch(facecolor=GENDER_PALETTE["m"], label="Male"),
        ]
        ax.legend(
            handles=legend_els
            + [Line2D([0], [0], color="k", linestyle="--", label=f"r={r:.2f}")],
            fontsize=9,
        )
        fig.tight_layout()
        save_panel(fig, out, f"fig22_intensity_rhythm_{panel_slug(label)}")


def fig23_anova(ws: NotebookWorkspace, out: Path) -> None:
    X_dur, y_dur = ws.X_dur, ws.y_dur
    DUR_FEATS = ws.DUR_FEATS
    f_scores_dur, _ = f_classif(StandardScaler().fit_transform(X_dur), y_dur)
    feat_order = np.argsort(f_scores_dur)[::-1]
    colors = ["#E74C3C" if i < 10 else "#AEC6CF" for i in range(len(DUR_FEATS))]
    fig, ax = new_panel((16, 5))
    ax.bar(
        range(len(DUR_FEATS)),
        f_scores_dur[feat_order],
        color=[colors[i] for i in range(len(DUR_FEATS))],
        edgecolor="white",
    )
    ax.set_xticks(range(len(DUR_FEATS)))
    ax.set_xticklabels([DUR_FEATS[i] for i in feat_order], rotation=90, fontsize=7)
    ax.set_ylabel("ANOVA F-statistic (vs speaker ID)")
    ax.set_title("Duration features ranked by speaker discriminability")
    fig.tight_layout()
    save_panel(fig, out, "fig23_anova_fscores")


def fig24_radar(ws: NotebookWorkspace, out: Path, results: dict) -> None:
    study_names = list(ws.STUDIES.keys())
    best_accs = [
        max(results[s].values(), key=lambda x: x["ACC"])["ACC"] for s in study_names
    ]
    best_uars = [
        max(results[s].values(), key=lambda x: x["UAR"])["UAR"] for s in study_names
    ]
    angles = np.linspace(0, 2 * np.pi, len(study_names), endpoint=False).tolist()
    angles += angles[:1]
    acc_vals = best_accs + best_accs[:1]
    uar_vals = best_uars + best_uars[:1]
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, acc_vals, "o-", linewidth=2, color="#2ECC71", label="Best ACC")
    ax.fill(angles, acc_vals, alpha=0.15, color="#2ECC71")
    ax.plot(angles, uar_vals, "s--", linewidth=2, color="#3498DB", label="Best UAR")
    ax.fill(angles, uar_vals, alpha=0.10, color="#3498DB")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(study_names, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8)
    ax.set_title("Best accuracy per feature study (radar)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    fig.tight_layout()
    save_panel(fig, out, "fig24_radar_summary")


def fig25_final_summary(
    ws: NotebookWorkspace, out: Path, results: dict, classifiers: dict
) -> None:
    study_names = list(ws.STUDIES.keys())
    top5_clfs = sorted(
        classifiers.keys(),
        key=lambda c: np.mean(
            [results[s].get(c, {}).get("ACC", 0) for s in study_names]
        ),
        reverse=True,
    )[:5]
    clf_colors2 = ["#E74C3C", "#2ECC71", "#3498DB", "#9B59B6", "#F39C12"]
    for metric in ["ACC", "UAR"]:
        fig, ax = new_panel((12, 7))
        data_matrix = np.array(
            [
                [results[s].get(c, {}).get(metric, 0) for s in study_names]
                for c in top5_clfs
            ]
        )
        x = np.arange(len(study_names))
        w = 0.15
        for i, (clf, row, color) in enumerate(zip(top5_clfs, data_matrix, clf_colors2)):
            offset = (i - 2) * w
            ax.bar(
                x + offset,
                row,
                w,
                label=clf,
                color=color,
                alpha=0.85,
                edgecolor="white",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(study_names, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} — top 5 classifiers × all studies")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9, loc="upper left")
        ax.axhline(1 / 24, color="gray", linestyle=":", alpha=0.5)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        fig.tight_layout()
        save_panel(fig, out, f"fig25_final_summary_{metric.lower()}", dpi=200)


def log_mannwhitney(ws: NotebookWorkspace, log=print) -> None:
    X_dur, gender_dur, DUR_FEATS = ws.X_dur, ws.gender_dur, ws.DUR_FEATS
    log("\n=== Mann-Whitney U: Gender Differences in Key Rhythmic Features ===")
    log(
        f"{'Feature':20s}  {'U-stat':>10s}  {'p-value':>10s}  {'Sig':>5s}  {'d (Cohen)':>10s}"
    )
    log("-" * 65)
    for feat in [
        "nPVI_V",
        "nPVI_C",
        "varcoV",
        "varcoC",
        "percentV",
        "rPVI_V",
        "rPVI_C",
        "nPVI-Syl",
    ]:
        idx = DUR_FEATS.index(feat)
        f_vals = X_dur[gender_dur == "f", idx]
        m_vals = X_dur[gender_dur == "m", idx]
        u_stat, p_val = stats.mannwhitneyu(f_vals, m_vals, alternative="two-sided")
        d = (f_vals.mean() - m_vals.mean()) / np.sqrt(
            (f_vals.std() ** 2 + m_vals.std() ** 2) / 2
        )
        sig = (
            "***"
            if p_val < 0.001
            else "**"
            if p_val < 0.01
            else "*"
            if p_val < 0.05
            else "ns"
        )
        log(f"{feat:20s}  {u_stat:>10.1f}  {p_val:>10.4f}  {sig:>5s}  {d:>10.3f}")


def log_kruskal(ws: NotebookWorkspace, log=print) -> None:
    X_dur, y_dur, DUR_FEATS = ws.X_dur, ws.y_dur, ws.DUR_FEATS
    log("\n=== Kruskal-Wallis: Speaker-Level Variance in PVI Features ===")
    log(f"{'Feature':20s}  {'H-stat':>10s}  {'p-value':>12s}  {'eta2':>8s}")
    log("-" * 60)
    for feat in [
        "nPVI_V",
        "nPVI_C",
        "varcoV",
        "varcoC",
        "percentV",
        "rPVI_V",
        "rPVI_C",
        "nPVI-Syl",
    ]:
        idx = DUR_FEATS.index(feat)
        groups = [X_dur[y_dur == s, idx] for s in np.unique(y_dur)]
        h_stat, p_val = stats.kruskal(*groups)
        n_total = len(X_dur)
        k = len(np.unique(y_dur))
        eta_sq = (h_stat - k + 1) / (n_total - k)
        log(f"{feat:20s}  {h_stat:>10.2f}  {p_val:>12.2e}  {eta_sq:>8.4f}")


def log_final_table(
    ws: NotebookWorkspace, results: dict, study_eer: dict, log=print
) -> None:
    feat_counts = {
        "Intensity": len(ws.INT_FEATS),
        "Duration": len(ws.DUR_FEATS),
        "MFCC": len(ws.MFCC_ONLY),
        "Int+Dur": len(ws.INT_FEATS) + len(ws.DUR_FEATS),
        "Int+MFCC": len(ws.INT_FEATS) + len(ws.MFCC_ONLY),
        "Dur+MFCC": len(ws.DUR_FEATS) + len(ws.MFCC_ONLY),
        "All": len(ws.DUR_FEATS) + len(ws.MFCC_STATIC_FEATS),
    }
    log("\n" + "=" * 70)
    log(" FINAL RESULTS SUMMARY — Persian Speaker Recognition (24 Speakers)")
    log("=" * 70)
    log(
        f"\n{'Study':15s}  {'Best Clf':15s}  {'ACC':>8s}  {'UAR':>8s}  {'F1':>8s}  {'EER':>8s}  {'# Feats':>8s}"
    )
    log("-" * 78)
    for sname in ws.STUDIES.keys():
        best_clf_r = max(results[sname], key=lambda c: results[sname][c]["ACC"])
        best = results[sname][best_clf_r]
        eer = study_eer.get(sname, float("nan"))
        log(
            f"{sname:15s}  {best_clf_r:15s}  {best['ACC']:>8.4f}  "
            f"{best['UAR']:>8.4f}  {best['F1']:>8.4f}  {eer:>8.4f}  {feat_counts[sname]:>8d}"
        )
    log("-" * 78)
    log("Chance level: 1/24 = 0.0417")
