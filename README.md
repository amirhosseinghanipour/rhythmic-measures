# Rhythmic Measures in Persian Read Speech Voice Style

Reproducibility code for rhythmic measures in Persian read speech

**Authors:** Homa Asadi, Amirhossein Ghanipour Amirhandeh  
**Repository:** https://github.com/amirhosseinghanipour/rhythmic-measures

**Tested with:** Python 3.10–3.13. See `requirements.txt` for a pinned dependency stack.

## Repository layout

```
rhythmic_measures/
  LICENSE
  pyproject.toml
  requirements.txt
  scripts/
    reproduce_manuscript.py
  tests/
  rhythmic_measures/
    dataset/
    analysis/
    notebook/
    ml/
  outputs/
```

## Install

```powershell
cd rhythmic_measures
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[full,test]"
```

## Data

Place `duration.csv`, `intensity.csv`, and `mfcc.csv` in `rhythmic_measures/dataset/`. Override with:

```powershell
$env:RHYTHMIC_MEASURES_DATA_ROOT = "C:\path\to\folder"
```

## Quick check

```powershell
python -m rhythmic_measures
```

Writes files in `outputs/quickcheck/`:

- `fig01_talker_stratification_intensity_rhythm.png`
- `fig01_talker_stratification_durational_rhythm.png`
- `fig01_talker_stratification_mfcc_static_delta_double_delta.png`

## Reproduce the balanced speaker-identification analysis

The final analysis compares MFCC alone and MFCC with duration, intensity, or
both. It retains one row per byte-identical WAV (the first utterance key),
keeps each speaker's repetitions of a sentence in the same fold, and selects
ten duration predictors within each training partition. All conditions use the
same held-out recordings and the same training procedure.

After installing the pinned dependencies, install PyTorch 2.8.0 for this
run. The manuscript analysis used Python 3.12.14 and PyTorch 2.8.0 on CPU.

```sh
python -m pip install torch==2.8.0
python scripts/reproduce_balanced_analysis.py --data /path/to/feature-exports --audio /path/to/wavs --out outputs/balanced
```

The data directory must contain `duration.csv`, `intensity.csv`, and
`mfcc.csv`. WAV names must match the utterance keys in those files plus
`.wav`. The output directory must be new. It receives the audio deduplication
log, paired predictions, fold and pooled scores, feature selections, tuning
results, six pairwise comparisons, and the accuracy figure. McNemar and both
sensitivity analyses use separate Holm corrections across the six contrasts.

## Reproduce the original exploratory outputs

```powershell
$env:RHYTHMIC_MEASURES_DEVICE = "cpu"   # recommended for exact DNN reproduction
python scripts/reproduce_manuscript.py
```

Figures `fig01`–`fig25`, `results_summary.csv`, and feature-selection CSVs go to `outputs/manuscript/`. Edit `RUN_TSNE`, `RUN_UMAP`, `RUN_DNN_CV`, and `RUN_ML_BENCHMARK` in `scripts/reproduce_manuscript.py` to skip slow steps.

## Tests

```powershell
pytest
```

Golden corpus checksums live in `tests/fixtures/golden_corpus.json` (regenerate with `python scripts/update_golden_fixtures.py` when the corpus export changes).

## Fast smoke run (no t-SNE / UMAP / DNN)

```powershell
$env:RHYTHMIC_MEASURES_DEVICE = "cpu"
python scripts/reproduce_smoke.py
```

Outputs under `outputs/smoke/` (EDA figures + utterance-level ML benchmark; ~tens of minutes on CPU).

## Reproducibility

- **Utterance-level CV:** `StratifiedKFold` on utterance rows, stratified by talker label (manuscript default).
- **Seeds:** 42 for Python, NumPy, sklearn, t-SNE/UMAP/PCA, and PyTorch (see `rhythmic_measures/config/reproducibility.py`).
- **Exact DNN match:** use CPU (`RHYTHMIC_MEASURES_DEVICE=cpu`); GPU may differ slightly.

## Citation

See [CITATION.cff](CITATION.cff).

## Package modules

| Path | Role |
|------|------|
| `domain/` | Corpus, speakers, study identifiers |
| `data/` | CSV ingestion and utterance alignment |
| `studies/` | Feature-block study matrices |
| `evaluation/` | Utterance-level CV, metrics |
| `notebook/` | Figure routines and `NotebookParityRunner` |
| `analysis/` | Feature ranking, collinearity pruning |
| `ml/` | Classifier bank, Speaker DNN, CV benchmark |
