
from __future__ import annotations

import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from . import config
from .io_utils import get_logger, savecsv, savejson

_POS_THRESHOLD = 0.5
_NEG_THRESHOLD = -0.5


def vader_label(compound: float) -> str:
    if compound >= _POS_THRESHOLD:
        return "Positive"
    if compound <= _NEG_THRESHOLD:
        return "Negative"
    return "Neutral"


def run_reliability_study(df: pd.DataFrame) -> dict:
    """Compare VADER heuristic labels against human labels on the full corpus."""
    log = get_logger()
    sia = SentimentIntensityAnalyzer()

    compound = df["clean"].apply(lambda t: sia.polarity_scores(t)["compound"])
    vader_lab = compound.apply(vader_label)
    vader_id = vader_lab.map(config.LABEL2ID).to_numpy()
    human_id = df["target"].to_numpy()

    kappa = cohen_kappa_score(human_id, vader_id)
    agreement = float((vader_id == human_id).mean())
    macro_f1 = f1_score(human_id, vader_id, average="macro")
    cm = confusion_matrix(human_id, vader_id, labels=[0, 1, 2])

    # per-class recall of VADER against the human ground truth
    per_class = {}
    for i, name in config.ID2LABEL.items():
        mask = human_id == i
        per_class[name] = float((vader_id[mask] == i).mean()) if mask.any() else 0.0

    log.info("VADER vs HUMAN  ── accuracy=%.3f  macro-F1=%.3f  Cohen's kappa=%.3f",
             agreement, macro_f1, kappa)
    log.info("  Interpretation: kappa in [0.21,0.40]=fair, [0.41,0.60]=moderate.")
    for name, rec in per_class.items():
        log.info("  VADER recall on human-%s: %.3f", name, rec)

    result = {
        "vader_vs_human_accuracy": round(agreement, 4),
        "vader_vs_human_macro_f1": round(macro_f1, 4),
        "vader_vs_human_cohen_kappa": round(kappa, 4),
        "vader_per_class_recall": {k: round(v, 4) for k, v in per_class.items()},
        "n": int(len(df)),
    }
    savejson(result, "label_reliability_vader_vs_human.json")

    cm_df = pd.DataFrame(
        cm,
        index=[f"human_{c}" for c in config.CLASS_NAMES],
        columns=[f"vader_{c}" for c in config.CLASS_NAMES],
    )
    savecsv(cm_df.reset_index(), "table_vader_vs_human_confusion.csv")

    # expose vectors for plotting
    result["_cm"] = cm
    result["_compound"] = compound.to_numpy()
    result["_vader_id"] = vader_id
    result["_human_id"] = human_id
    return result
