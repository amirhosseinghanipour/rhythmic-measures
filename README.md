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

## Reproduce manuscript outputs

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
