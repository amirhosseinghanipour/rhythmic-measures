from __future__ import annotations

import json

import pytest

from rhythmic_measures.config.reproducibility import configure_reproducibility
from rhythmic_measures.pipeline.facade import CorpusAnalysisApplication
from rhythmic_measures.testing.golden import corpus_utterance_key_digest


pytestmark = pytest.mark.requires_data


@pytest.fixture(autouse=True)
def _seed():
    configure_reproducibility()


def test_corpus_matches_golden_fixture(corpus_available, golden_fixture_path):
    if not corpus_available:
        pytest.skip("Corpus CSVs not found (see DATA.md)")

    expected = json.loads(golden_fixture_path.read_text(encoding="utf-8"))
    app = CorpusAnalysisApplication()
    corpus = app.load_corpus()
    cols = app.feature_columns(corpus)

    assert corpus.n_utterances == expected["n_utterances"]
    assert corpus.speaker_index.n_speakers == expected["n_talkers"]
    assert len(cols.duration_predictors) == expected["n_duration_predictors"]
    assert len(cols.intensity_predictors) == expected["n_intensity_predictors"]
    assert len(cols.mfcc_only_predictors) == expected["n_mfcc_only_predictors"]
    assert (
        corpus_utterance_key_digest(corpus) == expected["utterance_key_digest_sha256"]
    )
