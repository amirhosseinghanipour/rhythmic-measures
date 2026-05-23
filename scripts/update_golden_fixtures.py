"""Regenerate tests/fixtures/golden_corpus.json from the local corpus CSVs."""

from __future__ import annotations

import json
from pathlib import Path

from rhythmic_measures.config.paths import repository_root
from rhythmic_measures.config.reproducibility import configure_reproducibility
from rhythmic_measures.pipeline.facade import CorpusAnalysisApplication
from rhythmic_measures.testing.golden import corpus_utterance_key_digest


def main() -> None:
    configure_reproducibility()
    app = CorpusAnalysisApplication()
    corpus = app.load_corpus()
    cols = app.feature_columns(corpus)

    fixture = {
        "n_utterances": corpus.n_utterances,
        "n_talkers": corpus.speaker_index.n_speakers,
        "n_duration_predictors": len(cols.duration_predictors),
        "n_intensity_predictors": len(cols.intensity_predictors),
        "n_mfcc_only_predictors": len(cols.mfcc_only_predictors),
        "utterances_per_talker_min": int(
            min(
                corpus.speaker_class_ids.tolist().count(i)
                for i in range(corpus.speaker_index.n_speakers)
            )
        ),
        "utterances_per_talker_max": int(
            max(
                corpus.speaker_class_ids.tolist().count(i)
                for i in range(corpus.speaker_index.n_speakers)
            )
        ),
        "utterance_key_digest_sha256": corpus_utterance_key_digest(corpus),
    }

    out = repository_root() / "tests" / "fixtures" / "golden_corpus.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"Updated fixture: {out}")
    print(json.dumps(fixture, indent=2))


if __name__ == "__main__":
    main()
