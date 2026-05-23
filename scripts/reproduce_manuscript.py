"""
Regenerate manuscript figures and tables.

From the repository root (directory containing this ``scripts/`` folder):

    pip install -e ".[full]"
    python scripts/reproduce_manuscript.py
"""

from __future__ import annotations

from pathlib import Path

from rhythmic_measures.config.paths import (
    default_data_root,
    default_manuscript_output_dir,
)
from rhythmic_measures.config.reproducibility import configure_reproducibility
from rhythmic_measures.notebook.full_runner import NotebookParityRunner

OUTPUT_DIR: Path | None = None  # default: outputs/manuscript/
RUN_TSNE = True
RUN_UMAP = True
RUN_DNN_CV = True
RUN_ML_BENCHMARK = True


def main() -> None:
    configure_reproducibility()
    out = OUTPUT_DIR or default_manuscript_output_dir()
    runner = NotebookParityRunner(
        data_root=default_data_root(),
        output_dir=out,
        run_tsne=RUN_TSNE,
        run_umap=RUN_UMAP,
        run_dnn_cv=RUN_DNN_CV,
        run_ml_benchmark=RUN_ML_BENCHMARK,
    )
    runner.run(log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
