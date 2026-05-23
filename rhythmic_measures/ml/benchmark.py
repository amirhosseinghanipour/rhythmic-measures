"""10-fold utterance-level cross-validation across all study conditions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rhythmic_measures.evaluation.cv_splits import (
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_STATE,
    make_utterance_cv,
)
from rhythmic_measures.evaluation.sklearn_helpers import get_cv_proba, multiclass_eer
from rhythmic_measures.ml.classifier_bank import build_xgboost_eer_classifier
from rhythmic_measures.ml.torch_speaker_dnn import HAS_TORCH, cv_dnn
from rhythmic_measures.notebook.workspace import NotebookWorkspace


def run_sklearn_benchmark(
    ws: NotebookWorkspace,
    classifiers: dict,
    *,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    run_dnn: bool = True,
    dnn_epochs: int = 60,
    log: Callable[[str], None] | None = print,
) -> tuple[dict[str, dict[str, dict]], dict[str, float], pd.DataFrame]:
    skf = make_utterance_cv(n_splits=n_splits, random_state=random_state)
    results: dict[str, dict[str, dict]] = {}
    study_eer: dict[str, float] = {}

    for study_name, (X, y, _g) in ws.STUDIES.items():
        if log:
            log(
                f"\n{'=' * 60}\nSTUDY: {study_name}  |  X={X.shape}  "
                f"classes={len(np.unique(y))}  (utterance-level {n_splits}-fold CV)\n{'=' * 60}"
            )
        results[study_name] = {}

        for clf_name, clf in classifiers.items():
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
            cv_out = cross_validate(
                pipe,
                X,
                y,
                cv=skf,
                scoring={
                    "accuracy": "accuracy",
                    "balanced_accuracy": "balanced_accuracy",
                    "f1_macro": "f1_macro",
                },
                n_jobs=-1,
                return_train_score=False,
            )
            acc = float(cv_out["test_accuracy"].mean())
            uar = float(cv_out["test_balanced_accuracy"].mean())
            f1 = float(cv_out["test_f1_macro"].mean())
            acc_std = float(cv_out["test_accuracy"].std())
            results[study_name][clf_name] = {
                "ACC": acc,
                "UAR": uar,
                "F1": f1,
                "ACC_std": acc_std,
            }
            if log:
                log(
                    f"  {clf_name:15s}: ACC={acc:.4f}+-{acc_std:.4f}  UAR={uar:.4f}  F1={f1:.4f}"
                )

        if run_dnn and HAS_TORCH:
            if log:
                log(f"  {'DNN (PyTorch)':15s}: running {n_splits}-fold CV...")
            dnn_acc, dnn_std, dnn_uar, _du, dnn_f1, _df1, dnn_eer, _de = cv_dnn(
                X,
                y,
                n_splits=n_splits,
                epochs=dnn_epochs,
                random_state=random_state,
                log_fold=(
                    lambda fi, n, a, u, f, e: log(
                        f"    Fold {fi}/{n}: ACC={a:.4f}  UAR={u:.4f}  F1={f:.4f}  EER={e:.4f}"
                    )
                )
                if log
                else None,
            )
            results[study_name]["DNN"] = {
                "ACC": dnn_acc,
                "UAR": dnn_uar,
                "F1": dnn_f1,
                "EER": dnn_eer,
                "ACC_std": dnn_std,
            }
            if log:
                log(
                    f"  {'DNN (PyTorch)':15s}: ACC={dnn_acc:.4f}+-{dnn_std:.4f}  "
                    f"UAR={dnn_uar:.4f}  F1={dnn_f1:.4f}  EER={dnn_eer:.4f}"
                )
        elif run_dnn and not HAS_TORCH:
            if log:
                log("  DNN skipped: torch not installed")

        xgb_eer_clf = build_xgboost_eer_classifier()
        y_true_eer, y_proba_eer = get_cv_proba(
            X, y, xgb_eer_clf, n_splits=n_splits, random_state=random_state
        )
        study_eer[study_name] = float(multiclass_eer(y_true_eer, y_proba_eer))
        if log:
            log(f"  {'EER (XGB OVR)':15s}: {study_eer[study_name]:.4f}")

    rows = []
    for study, clf_dict in results.items():
        for clf, metrics in clf_dict.items():
            rows.append({"Study": study, "Classifier": clf, **metrics})
    df_results = pd.DataFrame(rows)
    df_results = df_results.sort_values(["Study", "ACC"], ascending=[True, False])
    for col in ("ACC", "UAR", "F1"):
        if col in df_results.columns:
            df_results[col] = df_results[col].round(4)
    if log:
        log("\nAll studies evaluated.")
    return results, study_eer, df_results
