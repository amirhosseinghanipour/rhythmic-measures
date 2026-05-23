"""Filesystem layout for tabular corpus exports and reproducibility outputs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def repository_root() -> Path:
    return package_root().parent


def default_data_root() -> Path:
    env = os.environ.get("RHYTHMIC_MEASURES_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()

    bundled = package_root() / "dataset"
    if (bundled / "duration.csv").is_file():
        return bundled

    legacy = package_root().parents[2]
    if (legacy / "duration.csv").is_file():
        return legacy

    return bundled


def default_manuscript_output_dir() -> Path:
    """Full pipeline outputs (fig01–fig25, CSV tables)."""
    d = repository_root() / "outputs" / "manuscript"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_quickcheck_output_dir() -> Path:
    d = repository_root() / "outputs" / "quickcheck"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass(frozen=True)
class CorpusFileLayout:
    duration_csv: Path
    intensity_csv: Path
    mfcc_csv: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> CorpusFileLayout:
        base = (root or default_data_root()).resolve()
        return cls(
            duration_csv=base / "duration.csv",
            intensity_csv=base / "intensity.csv",
            mfcc_csv=base / "mfcc.csv",
        )

    def assert_all_exist(self) -> None:
        missing = [
            p
            for p in (self.duration_csv, self.intensity_csv, self.mfcc_csv)
            if not p.is_file()
        ]
        if missing:
            paths = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(f"Missing corpus CSV export(s): {paths}")
