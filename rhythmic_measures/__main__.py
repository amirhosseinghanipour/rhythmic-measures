"""Load corpus, print inventory report, and export talker stratification figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from rhythmic_measures.config.reproducibility import configure_reproducibility
from rhythmic_measures.pipeline.facade import CorpusAnalysisApplication


def main() -> None:
    configure_reproducibility()
    app = CorpusAnalysisApplication()
    print(app.run_inventory_report())
    out = app.export_talker_stratification_figure()
    print(f"\nExported: {out}")


if __name__ == "__main__":
    main()
