from __future__ import annotations

from pathlib import Path

import pytest

from rhythmic_measures.config.paths import CorpusFileLayout, default_data_root


def _corpus_csvs_present() -> bool:
    layout = CorpusFileLayout.from_root(default_data_root())
    return all(
        p.is_file()
        for p in (layout.duration_csv, layout.intensity_csv, layout.mfcc_csv)
    )


@pytest.fixture(scope="session")
def corpus_available() -> bool:
    return _corpus_csvs_present()


@pytest.fixture(scope="session")
def golden_fixture_path() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "golden_corpus.json"
