from __future__ import annotations

from collections import Counter

import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE

from . import config
from .io_utils import get_logger


def resample(X: np.ndarray, y: np.ndarray, method: str = "adasyn"):
    """Oversample the minority classes in the TRAINING features only."""
    log = get_logger()
    sampler = (ADASYN(random_state=config.RANDOM_STATE) if method == "adasyn"
               else SMOTE(random_state=config.RANDOM_STATE))
    Xr, yr = sampler.fit_resample(X, y)
    log.info("  %s: %s -> %s", method.upper(), dict(Counter(y)), dict(Counter(yr)))
    return Xr, yr


def compare(X: np.ndarray, y: np.ndarray) -> dict:
    """Return before/ADASYN/SMOTE distributions for reporting & plotting."""
    _, y_ada = resample(X, y, "adasyn")
    _, y_smo = resample(X, y, "smote")
    return {
        "before": dict(Counter(y)),
        "adasyn": dict(Counter(y_ada)),
        "smote": dict(Counter(y_smo)),
    }
