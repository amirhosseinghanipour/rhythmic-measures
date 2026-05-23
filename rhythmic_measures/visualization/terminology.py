"""Map Praat export tokens to definitions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import ClassVar


def _intensity_lexicon() -> dict[str, str]:
    return {
        "meanM": "Mean intensity, metrically stressed intervals",
        "stdevM": "Standard deviation of intensity, metrically stressed intervals",
        "varcoM": "Varco (intensity), metrically stressed intervals",
        "meanP": "Mean intensity, post-tonic / peripheral intervals",
        "stdevP": "Standard deviation of intensity, post-tonic / peripheral intervals",
        "varcoP": "Varco (intensity), post-tonic / peripheral intervals",
        "rPVIm": "Raw pairwise variability index (intensity), metric context",
        "nPVIm": "Normalised pairwise variability index (intensity), metric context",
        "rPVIp": "Raw pairwise variability index (intensity), peripheral context",
        "nPVIp": "Normalised pairwise variability index (intensity), peripheral context",
    }


def _span_human(span: str) -> str:
    return {
        "C": "consonantal",
        "V": "vocalic",
        "CV": "CV-cycle",
        "Syl": "syllable",
        "Seg": "segment",
        "Con": "consonant",
        "Vow": "vowel",
        "Peak": "prominence",
        "CVLn": "CV-cycle (log-normalised)",
        "CLn": "consonantal (log-normalised)",
        "VLn": "vocalic (log-normalised)",
    }.get(span, span.lower().replace("_", " "))


@dataclass
class AcousticFeatureNomenclature:
    intensity_labels: dict[str, str] = field(default_factory=_intensity_lexicon)

    _DURATION_EXACT: ClassVar[dict[str, str]] = {
        "percentV": "%V — proportion of vocalic interval duration",
        "rateCV": "Articulation rate, CV cycles (cycles · s⁻¹)",
    }

    def feature_label(self, column_name: str) -> str:
        token = column_name.strip()
        if token in self.intensity_labels:
            return self.intensity_labels[token]
        if token in self._DURATION_EXACT:
            return self._DURATION_EXACT[token]
        if m := re.match(r"^(rate|mean|delta|varco)([A-Za-z]+)$", token):
            stat, span = m.group(1), m.group(2)
            h = _span_human(span)
            if stat == "rate":
                return f"Articulation rate, {h} intervals (intervals · s⁻¹)"
            if stat == "mean":
                return f"Mean {h} interval duration (s)"
            if stat == "delta":
                return f"Δ ({h} intervals) — standard deviation of duration (s)"
            if stat == "varco":
                return f"Varco (normalised variability), {h} intervals"
        if re.match(r"^rPVI_peak$", token, re.I):
            return "Raw PVI, inter-prominence intervals"
        if re.match(r"^nPVI_peak$", token, re.I):
            return "Normalised PVI, inter-prominence intervals"
        if m := re.match(r"^rPVI[-_]([A-Za-z]+)$", token):
            return f"Raw PVI, {_span_human(m.group(1))} intervals"
        if m := re.match(r"^nPVI[-_]([A-Za-z]+)$", token):
            return f"Normalised PVI, {_span_human(m.group(1))} intervals"
        if re.match(r"^(meanPeakLn|meanPeak|ratePeak|deltaPeak|varcoPeak)", token):
            return self._duration_peak_label(token)
        if m := re.match(r"^(MFCC|Delta|Delta2)_([0-9]+)$", token):
            family, order = m.group(1), m.group(2)
            if family == "MFCC":
                return f"Static MFCC — coefficient order {order}"
            if family == "Delta":
                return f"Δ MFCC — coefficient order {order}"
            return f"ΔΔ MFCC — coefficient order {order}"
        return token.replace("_", " ")

    @staticmethod
    def _duration_peak_label(token: str) -> str:
        if token.startswith("ratePeak"):
            return "Prominence rate (peaks · s⁻¹)"
        if token.startswith("meanPeak"):
            return "Mean inter-prominence interval (s)"
        if token.startswith("meanPeakLn"):
            return "Mean log inter-prominence interval"
        if token.startswith("deltaPeak"):
            return "Δ — SD of inter-prominence intervals (s)"
        if token.startswith("varcoPeak"):
            return "Varco, inter-prominence intervals"
        if token.startswith("rPVI_peak"):
            return "Raw PVI, inter-prominence intervals"
        if token.startswith("nPVI_peak"):
            return "Normalised PVI, inter-prominence intervals"
        return token

    @staticmethod
    def corpus_descriptor_short() -> str:
        return "Persian read-speech corpus (24 talkers; balanced sentences)"

    @staticmethod
    def talker_axis_label() -> str:
        return "Talker (corpus identifier)"

    @staticmethod
    def utterance_count_axis_label() -> str:
        return "Number of utterances"

    @staticmethod
    def probability_density_label() -> str:
        return "Probability density"
