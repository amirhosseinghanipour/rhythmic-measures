"""Reproduce the balanced, paired speaker-identification analysis on CPU."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, t
import sklearn
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

from rhythmic_measures.analysis.stepwise_wilks import stepwise_wilks
from rhythmic_measures.config.paths import CorpusFileLayout
from rhythmic_measures.data.repository import CsvCorpusRepository
from rhythmic_measures.features.bundle import FeatureColumnBundle
from rhythmic_measures.ml.torch_speaker_dnn import train_dnn

matplotlib.use("Agg")

CONDITIONS = ("MFCC", "MFCC + Duration", "MFCC + Intensity", "MFCC + Duration + Intensity")
EPOCHS = (30, 60)


def make_blocks(mfcc, duration, intensity, names, y, train):
    selected = stepwise_wilks(duration[train], y[train], list(names), 10)
    if len(selected) != 10:
        raise ValueError("Expected exactly ten duration predictors")
    dur = duration[:, [names.index(name) for name in selected.feature]]
    return selected, (
        mfcc,
        np.column_stack((mfcc, dur)),
        np.column_stack((mfcc, intensity)),
        np.column_stack((mfcc, dur, intensity)),
    )


def predict(block, y, train, test, epochs, seed):
    scaler = StandardScaler().fit(block[train])
    _, _, _, prediction = train_dnn(
        scaler.transform(block[train]), y[train], scaler.transform(block[test]), y[test],
        input_dim=block.shape[1], n_classes=len(np.unique(y)),
        epochs=epochs, device=torch.device("cpu"), seed=seed,
    )
    return prediction


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    result = np.empty(len(values))
    result[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return result


def compare(oof, fold_stats):
    rows = []
    n = len(oof)
    ratio = np.mean(fold_stats["n"] / (n - fold_stats["n"]))
    folds = fold_stats.pivot(index="fold", columns="condition", values="accuracy")
    rng = np.random.default_rng(42)
    signs = rng.choice([-1, 1], size=(99999, oof.truth.nunique())).astype(np.int16)
    for a, b in combinations(CONDITIONS, 2):
        ca, cb = oof[a] == oof.truth, oof[b] == oof.truth
        gains = int((~ca & cb).sum())
        losses = int((ca & ~cb).sum())
        discordant = gains + losses
        mcnemar = binomtest(gains, discordant).pvalue if discordant else 1.0
        difference = folds[b] - folds[a]
        se = difference.std(ddof=1) * np.sqrt(1 / len(folds) + ratio)
        mean = difference.mean()
        p_fold = 2 * t.sf(abs(mean / se), len(folds) - 1) if se else np.nan
        half = t.ppf(.975, len(folds) - 1) * se
        cluster = (cb.astype(int) - ca.astype(int)).groupby(oof.truth).sum().to_numpy(dtype=np.int16)
        p_cluster = (1 + (np.abs(signs @ cluster) >= abs(cluster.sum())).sum()) / (1 + len(signs))
        rows.append(dict(
            reference=a, comparison=b, both_correct=int((ca & cb).sum()),
            both_incorrect=int((~ca & ~cb).sum()), gains=gains, losses=losses,
            delta_pp=100 * (gains - losses) / n,
            matched_odds_ratio=gains / losses if losses else (np.inf if gains else np.nan),
            mcnemar_p=mcnemar, fold_mean_delta_pp=100 * mean,
            fold_delta_sd_pp=100 * difference.std(ddof=1),
            fold_corrected_ci_low_pp=100 * (mean - half),
            fold_corrected_ci_high_pp=100 * (mean + half),
            fold_corrected_t_p=p_fold, talker_sign_flip_p=p_cluster,
        ))
    result = pd.DataFrame(rows)
    for name in ("mcnemar_p", "fold_corrected_t_p", "talker_sign_flip_p"):
        valid = result[name].notna()
        result.loc[valid, name + "_holm"] = holm(result[name].fillna(1))[valid]
    return result


def accuracy_figure(summary, folds, out):
    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    for i, name in enumerate(CONDITIONS):
        values = folds.loc[folds.condition == name, "accuracy"]
        ax.scatter(100 * values, i + np.linspace(-.13, .13, len(values)), s=15,
                   color="#819db7", alpha=.8)
        accuracy = 100 * summary.loc[name, "pooled_accuracy"]
        ax.scatter(accuracy, i, marker="D", s=40, color="#10456c", zorder=3)
        ax.text(1.01, i, f"{accuracy:.2f}%", transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(4), CONDITIONS)
    ax.invert_yaxis()
    ax.set_xlabel("Speaker identification accuracy (%)")
    ax.set_title("Accuracy by feature condition", loc="left")
    ax.grid(axis="x", color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=.12, y=.28)
    fig.savefig(out / "accuracy.png", dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    layout = CorpusFileLayout.from_root(args.data)
    corpus = CsvCorpusRepository(layout).load_aligned()
    columns = FeatureColumnBundle.from_frames(corpus.duration_frame, corpus.intensity_frame, corpus.mfcc_frame)
    names = columns.duration_predictors
    mfcc_names = tuple(f"{prefix}_{j}" for prefix in ("MFCC", "Delta", "Delta2") for j in range(1, 14))
    intensity_names = ("meanM", "stdevM", "varcoM", "meanP", "stdevP", "varcoP", "rPVIm", "nPVIm", "rPVIp", "nPVIp")
    if set(columns.mfcc_only_predictors) != set(mfcc_names) or set(columns.intensity_predictors) != set(intensity_names):
        raise ValueError("Unexpected MFCC or intensity column names")
    mfcc = corpus.mfcc_frame[list(mfcc_names)].to_numpy(dtype=float)
    intensity = corpus.intensity_frame[list(intensity_names)].to_numpy(dtype=float)
    duration = corpus.duration_frame[list(names)].to_numpy(dtype=float)
    y = corpus.speaker_class_ids
    if not corpus.utterance_key.is_unique or not all(np.isfinite(x).all() for x in (mfcc, intensity, duration)):
        raise ValueError("Duplicate utterance keys or nonfinite predictors")
    if len(names) != 59 or len(np.bincount(y)) != 24 or not np.all(np.bincount(y) == 108):
        raise ValueError("Corpus does not match expected feature inventory and talker counts")
    keys = corpus.utterance_key.to_numpy()
    digests = [sha256((args.audio / f"{key}.wav").read_bytes()).hexdigest() for key in keys]
    first_key_by_digest = {}
    for key, digest in zip(keys, digests, strict=True):
        first_key_by_digest.setdefault(digest, key)
    retained = np.asarray([key == first_key_by_digest[digest] for key, digest in zip(keys, digests, strict=True)])
    pd.DataFrame({
        "utterance": keys, "wav_sha256": digests, "retained": retained,
        "retained_utterance": [first_key_by_digest[digest] for digest in digests],
    }).to_csv(args.out / "audio_deduplication.csv", index=False)
    if len(first_key_by_digest) != 2431:
        raise ValueError("Unexpected number of unique source WAVs")
    keys, mfcc, duration, intensity, y = (a[retained] for a in (keys, mfcc, duration, intensity, y))
    if len(np.unique(mfcc, axis=0)) != len(mfcc):
        raise ValueError("Exact MFCC identity after audio deduplication")
    groups = np.array([key.rsplit("-", 1)[0] for key in keys])
    outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    fold_records, selections, tuning, predictions = [], [], [], []
    for fold, (train, test) in enumerate(outer.split(mfcc, y, groups), 1):
        seed = 41 + fold
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        i_fit, i_val = next(inner.split(mfcc[train], y[train], groups[train]))
        fit, val = train[i_fit], train[i_val]
        if (set(groups[train]) & set(groups[test]) or set(groups[fit]) & set(groups[val])
                or any(len(np.unique(y[idx])) != 24 for idx in (train, test, fit, val))):
            raise ValueError("Group overlap or missing speaker in a training or evaluation partition")
        _, inner_blocks = make_blocks(mfcc, duration, intensity, names, y, fit)
        means = {}
        for epochs in EPOCHS:
            scores = {}
            for name, block in zip(CONDITIONS, inner_blocks, strict=True):
                scores[name] = np.mean(predict(block, y, fit, val, epochs, seed) == y[val])
            means[epochs] = np.mean(list(scores.values()))
            tuning.append(dict(fold=fold, epochs=epochs, mean_accuracy=means[epochs], **scores))
        best = max(EPOCHS, key=means.get)
        selected, blocks = make_blocks(mfcc, duration, intensity, names, y, train)
        selections.append(selected.assign(fold=fold))
        paired = dict(utterance=keys[test], truth=y[test], fold=fold)
        for name, block in zip(CONDITIONS, blocks, strict=True):
            pred = predict(block, y, train, test, best, seed)
            paired[name] = pred
            fold_records.append(dict(
                fold=fold, condition=name, n=len(test), features=block.shape[1], epochs=best,
                accuracy=np.mean(pred == y[test]), balanced_accuracy=balanced_accuracy_score(y[test], pred),
                macro_f1=f1_score(y[test], pred, average="macro"),
            ))
        predictions.append(pd.DataFrame(paired))
        print(f"Fold {fold} complete, selected {best} epochs", flush=True)
    oof = pd.concat(predictions, ignore_index=True)
    if not oof.utterance.is_unique or set(oof.utterance) != set(keys):
        raise ValueError("Predictions do not cover exactly the same corpus once per condition")
    folds = pd.DataFrame(fold_records)
    summary = folds.groupby("condition", sort=False).agg(
        features=("features", "first"), fold_mean_accuracy=("accuracy", "mean"),
        fold_accuracy_sd=("accuracy", "std"),
    )
    for name in CONDITIONS:
        summary.loc[name, "correct"] = (oof[name] == oof.truth).sum()
        summary.loc[name, "pooled_accuracy"] = (oof[name] == oof.truth).mean()
        summary.loc[name, "pooled_macro_f1"] = f1_score(oof.truth, oof[name], average="macro")
        summary.loc[name, "pooled_balanced_accuracy"] = balanced_accuracy_score(oof.truth, oof[name])
    oof.to_csv(args.out / "paired_predictions.csv", index=False)
    folds.to_csv(args.out / "fold_results.csv", index=False)
    summary.to_csv(args.out / "condition_results.csv")
    pd.concat(selections).to_csv(args.out / "duration_selection.csv", index=False)
    pd.DataFrame(tuning).to_csv(args.out / "inner_tuning.csv", index=False)
    compare(oof, folds).to_csv(args.out / "pairwise_comparisons.csv", index=False)
    accuracy_figure(summary, folds, args.out)
    metadata = dict(
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        scipy=scipy.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
        matplotlib=matplotlib.__version__, device="CPU", torch_threads=1,
        corpus_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in (
            layout.duration_csv, layout.intensity_csv, layout.mfcc_csv)},
    )
    (args.out / "versions_and_inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
