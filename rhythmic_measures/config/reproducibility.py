"""Global RNG seeds for manuscript reproduction."""

from __future__ import annotations

import os
import random
import warnings

import numpy as np

DEFAULT_SEED = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def set_torch_seed(seed: int = DEFAULT_SEED, *, deterministic: bool = True) -> None:
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def suppress_known_pipeline_warnings() -> None:
    warnings.filterwarnings(
        "ignore",
        message="n_jobs value .* overridden to 1 by setting random_state.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
        category=UserWarning,
    )


def configure_reproducibility(seed: int = DEFAULT_SEED) -> None:
    set_global_seed(seed)
    set_torch_seed(seed, deterministic=True)
    suppress_known_pipeline_warnings()


def preferred_torch_device():
    mode = os.environ.get("RHYTHMIC_MEASURES_DEVICE", "auto").strip().lower()
    try:
        import torch
    except ImportError:
        return None
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
