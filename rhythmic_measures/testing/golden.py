"""Golden corpus checksum helpers for regression tests."""

from __future__ import annotations

import hashlib

from rhythmic_measures.domain.corpus import AlignedCorpus


def corpus_utterance_key_digest(corpus: AlignedCorpus) -> str:
    keys = corpus.utterance_key.astype(str).tolist()
    step = max(1, len(keys) // 16)
    payload = f"{len(keys)}|" + keys[0] + "|" + keys[-1] + "|" + "|".join(keys[::step])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
