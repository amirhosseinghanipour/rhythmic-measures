"""
Abbreviated manuscript reproduction.

Omits t-SNE, UMAP, DNN cross-validation, and summary figures that require the full
benchmark and neural training. Suitable for continuous-integration checks.

    pip install -e ".[full]"
    python scripts/reproduce_smoke.py
"""

from __future__ import annotations

from pathlib import Path

from rhythmic_measures.config.paths import default_data_root, repository_root
from rhythmic_measures.config.reproducibility import configure_reproducibility
from rhythmic_measures.notebook.full_runner import NotebookParityRunner


def main() -> None:
    configure_reproducibility()
    out = repository_root() / "outputs" / "smoke"
    runner = NotebookParityRunner(
        data_root=default_data_root(),
        output_dir=Path(out),
        run_tsne=False,
        run_umap=False,
        run_dnn_cv=False,
        run_ml_benchmark=True,
    )
    runner.run(log=lambda m: print(m, flush=True))
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
