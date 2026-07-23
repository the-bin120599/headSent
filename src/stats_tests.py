from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

from . import config
from .io_utils import get_logger


def bootstrap_ci(predictions: dict[str, np.ndarray], y_test: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = len(y_test)
    idx_boot = [rng.integers(0, n, n) for _ in range(config.BOOTSTRAP_ROUNDS)]
    rows = []
    for name, y_pred in predictions.items():
        scores = np.array([
            f1_score(y_test[b], y_pred[b], average="macro", zero_division=0)
            for b in idx_boot
        ])
        lo, hi = np.percentile(scores, [2.5, 97.5])
        rows.append({
            "Model": name,
            "Macro_F1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "CI95_low": round(lo, 4),
            "CI95_high": round(hi, 4),
            "CI_width": round(hi - lo, 4),
        })
    return pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)


def mcnemar_vs_best(predictions: dict[str, np.ndarray], y_test: np.ndarray,
                    best_name: str) -> pd.DataFrame:
    log = get_logger()
    best_correct = predictions[best_name] == y_test
    rows = []
    for name, y_pred in predictions.items():
        if name == best_name:
            continue
        other_correct = y_pred == y_test
        # 2x2: (best correct?) x (other correct?)
        n01 = int(np.sum(best_correct & ~other_correct))   # best right, other wrong
        n10 = int(np.sum(~best_correct & other_correct))   # best wrong, other right
        table = [[int(np.sum(best_correct & other_correct)), n01],
                 [n10, int(np.sum(~best_correct & ~other_correct))]]
        res = mcnemar(table, exact=(n01 + n10) < 25, correction=True)
        rows.append({
            "Comparison": f"{best_name} vs {name}",
            "best_only_correct": n01,
            "other_only_correct": n10,
            "statistic": round(float(res.statistic), 4),
            "p_value": round(float(res.pvalue), 5),
            "significant@0.05": bool(res.pvalue < config.ALPHA),
        })
        log.info("  McNemar %s vs %-18s p=%.4f %s", best_name, name, res.pvalue,
                 "(significant)" if res.pvalue < config.ALPHA else "")
    return pd.DataFrame(rows)


def friedman_nemenyi(fold_scores: dict[str, list[float]]) -> tuple[dict, pd.DataFrame]:
    """
    Friedman test across CV folds + Nemenyi post-hoc.
    ``fold_scores`` maps model -> list of per-fold macro-F1 (same folds/order).
    """
    from scipy.stats import friedmanchisquare
    import scikit_posthocs as sp

    log = get_logger()
    names = list(fold_scores.keys())
    matrix = np.array([fold_scores[n] for n in names])          # models x folds
    stat, p = friedmanchisquare(*matrix)
    log.info("  Friedman chi2=%.4f  p=%.5f  %s", stat, p,
             "(models differ)" if p < config.ALPHA else "(no significant difference)")

    mean_rank = pd.Series(
        (-matrix).argsort(axis=0).argsort(axis=0).mean(axis=1) + 1, index=names
    ).sort_values()

    # Nemenyi expects samples x groups (folds x models)
    nemenyi = sp.posthoc_nemenyi_friedman(matrix.T)
    nemenyi.index = names
    nemenyi.columns = names

    omnibus = {
        "friedman_chi2": round(float(stat), 4),
        "friedman_p": round(float(p), 5),
        "significant@0.05": bool(p < config.ALPHA),
        "mean_ranks": {k: round(float(v), 3) for k, v in mean_rank.items()},
    }
    return omnibus, nemenyi
