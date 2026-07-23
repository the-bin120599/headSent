from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from . import config
from .io_utils import get_logger


def summarise(predictions: dict[str, np.ndarray], y_test: np.ndarray) -> pd.DataFrame:
    """One row per model: accuracy, kappa, macro/weighted P/R/F1."""
    rows = []
    for name, y_pred in predictions.items():
        rep = classification_report(y_test, y_pred,
                                    target_names=config.CLASS_NAMES,
                                    output_dict=True, zero_division=0)
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Cohen_kappa": round(cohen_kappa_score(y_test, y_pred), 4),
            "Macro_Precision": round(rep["macro avg"]["precision"], 4),
            "Macro_Recall": round(rep["macro avg"]["recall"], 4),
            "Macro_F1": round(rep["macro avg"]["f1-score"], 4),
            "Weighted_F1": round(rep["weighted avg"]["f1-score"], 4),
        })
    return pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)


def per_class_table(predictions: dict[str, np.ndarray], y_test: np.ndarray) -> pd.DataFrame:
    """Per-class precision/recall/F1 + sensitivity/specificity/PPV/NPV, all models."""
    out = []
    for name, y_pred in predictions.items():
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        for i, cls in config.ID2LABEL.items():
            TP = cm[i, i]
            FP = cm[:, i].sum() - TP
            FN = cm[i, :].sum() - TP
            TN = cm.sum() - TP - FP - FN
            out.append({
                "Model": name, "Class": cls,
                "Precision": round(TP / (TP + FP), 4) if TP + FP else 0.0,
                "Recall_Sensitivity": round(TP / (TP + FN), 4) if TP + FN else 0.0,
                "Specificity": round(TN / (TN + FP), 4) if TN + FP else 0.0,
                "NPV": round(TN / (TN + FN), 4) if TN + FN else 0.0,
                "F1": round(2 * TP / (2 * TP + FP + FN), 4) if (2 * TP + FP + FN) else 0.0,
                "Support": int(TP + FN),
            })
    return pd.DataFrame(out)


def best_model_report(predictions: dict[str, np.ndarray], y_test: np.ndarray,
                      best_name: str) -> str:
    return classification_report(y_test, predictions[best_name],
                                 target_names=config.CLASS_NAMES, zero_division=0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)
