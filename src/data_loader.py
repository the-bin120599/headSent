from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .io_utils import get_logger
from .preprocessing import clean_text


@dataclass
class Dataset:
    """A prepared, split corpus. Indices are contiguous 0..N-1."""
    df: pd.DataFrame            # columns: title, clean, label, target
    train_idx: np.ndarray
    val_idx: np.ndarray         # subset of train, for transformer early stopping
    test_idx: np.ndarray

    @property
    def train(self) -> pd.DataFrame:
        return self.df.loc[self.train_idx]

    @property
    def val(self) -> pd.DataFrame:
        return self.df.loc[self.val_idx]

    @property
    def test(self) -> pd.DataFrame:
        return self.df.loc[self.test_idx]

    @property
    def y_train(self) -> np.ndarray:
        return self.df.loc[self.train_idx, "target"].to_numpy()

    @property
    def y_test(self) -> np.ndarray:
        return self.df.loc[self.test_idx, "target"].to_numpy()


def _normalise_label(raw: str) -> str | None:
    """Map free-form annotation strings onto the canonical class names."""
    if not isinstance(raw, str):
        return None
    key = raw.strip().capitalize()
    return key if key in config.LABEL2ID else None


def load_dataset() -> Dataset:
    log = get_logger()
    df = pd.read_csv(config.DATA_PATH)
    log.info("Raw annotated file: %d rows, columns=%s", len(df), list(df.columns))

    df = df.rename(columns={config.TEXT_COL: "title", config.LABEL_COL: "sentiment"})
    df = df[["title", "sentiment"]].copy()

    # 1) normalise labels, drop unmappable ones
    df["label"] = df["sentiment"].apply(_normalise_label)
    bad = int(df["label"].isna().sum())
    if bad:
        log.info("Dropped %d rows with unmappable labels.", bad)
    df = df.dropna(subset=["label"])

    # 2) drop blanks and exact duplicate (title,label) pairs — de-noises the
    #    section-heading rows ("Asia", "World", ...) repeated across sources.
    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"] != ""]
    before = len(df)
    df = df.drop_duplicates(subset=["title", "label"])
    log.info("Removed %d exact duplicate (title,label) rows.", before - len(df))

    # 3) clean text for the lexical view
    df["clean"] = df["title"].apply(clean_text)
    blank = df["clean"].str.strip() == ""
    if blank.any():
        log.info("Dropped %d rows blank after cleaning (non-English / symbols).",
                 int(blank.sum()))
    df = df[~blank].reset_index(drop=True)

    # 4) integer targets
    df["target"] = df["label"].map(config.LABEL2ID).astype(int)

    log.info("Final corpus: %d headlines.", len(df))
    log.info("Class counts: %s",
             {config.ID2LABEL[k]: int(v)
              for k, v in sorted(df["target"].value_counts().items())})

    # 5) stratified split (test) then carve a stratified validation set from train
    idx = df.index.to_numpy()
    y = df["target"].to_numpy()
    train_idx, test_idx = train_test_split(
        idx, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    y_train = df.loc[train_idx, "target"].to_numpy()
    tr_idx, val_idx = train_test_split(
        train_idx, test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE, stratify=y_train
    )
    log.info("Split -> train=%d (of which val=%d)  test=%d",
             len(train_idx), len(val_idx), len(test_idx))

    return Dataset(df=df, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
