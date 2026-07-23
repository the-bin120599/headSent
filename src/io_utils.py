from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, TypeVar

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from .config import PATHS

_LOGGER_NAME = "sa"


def setup_logging() -> logging.Logger:
    """Configure a logger that writes to both stdout and a timestamped file."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = PATHS.logs / f"run_{ts}.txt"

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    logger.propagate = False

    logger.info("Log file: %s", log_file.resolve())
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def section(title: str) -> None:
    log = get_logger()
    log.info("=" * 78)
    log.info("  %s", title)
    log.info("=" * 78)


def savefig(name: str) -> Path:
    path = PATHS.images / name
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    get_logger().info("  [IMG] saved -> %s", path)
    return path


def savecsv(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = PATHS.csv / name
    df.to_csv(path, index=index)
    get_logger().info("  [CSV] saved -> %s", path)
    return path


def savejson(obj: dict, name: str) -> Path:
    path = PATHS.csv / name
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
    get_logger().info("  [JSON] saved -> %s", path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Checkpointing (resume-after-interrupt)
#
# Each expensive stage is wrapped in `checkpoint(name, compute)`. The first run
# computes the result and pickles it to outputs/checkpoints/<name>.pkl; a later
# run finds the pickle and loads it instead of recomputing, so an interrupted
# pipeline restarts from the last completed stage. Delete a single .pkl (or the
# whole checkpoints/ dir) to force that stage — and everything after it — to
# recompute. Cheap side-effects (plots, CSV/JSON tables) stay OUTSIDE the
# wrapped compute so they always regenerate from the cached data.
# ─────────────────────────────────────────────────────────────────────────────
T = TypeVar("T")


def checkpoint(name: str, compute: Callable[[], T], *, enabled: bool = True) -> T:
    """Return the cached result for `name`, else run `compute()` and cache it."""
    log = get_logger()
    path = PATHS.checkpoints / f"{name}.pkl"
    if enabled and path.exists():
        log.info("  [CKPT] resume -> loading '%s', skipping recompute (%s)", name, path)
        return joblib.load(path)
    result = compute()
    if enabled:
        joblib.dump(result, path)
        log.info("  [CKPT] saved -> %s", path)
    return result


def clear_checkpoints() -> None:
    """Delete every cached stage so the next run recomputes from scratch."""
    log = get_logger()
    removed = 0
    for pkl in PATHS.checkpoints.glob("*.pkl"):
        pkl.unlink()
        removed += 1
    log.info("  [CKPT] cleared %d checkpoint(s) from %s", removed, PATHS.checkpoints)
