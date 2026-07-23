
from __future__ import annotations

import numpy as np
from scipy.stats import randint as sp_randint
from scipy.stats import uniform
from sklearn.ensemble import (AdaBoostClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from . import config
from .io_utils import get_logger


def base_estimators() -> dict:
    rs = config.RANDOM_STATE
    return {
        "DecisionTree": DecisionTreeClassifier(random_state=rs),
        "RandomForest": RandomForestClassifier(random_state=rs, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(random_state=rs),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=rs),
        "CatBoost": CatBoostClassifier(logging_level="Silent", random_state=rs),
        "XGBoost": XGBClassifier(random_state=rs, verbosity=0, eval_metric="mlogloss"),
    }


def search_spaces() -> dict:
    return {
        "XGBoost": {
            "n_estimators": sp_randint(50, 300),
            "learning_rate": uniform(0.01, 0.3),
            "max_depth": sp_randint(3, 10),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_alpha": uniform(0.0, 0.5),
            "reg_lambda": uniform(0.5, 1.5),
        },
        "CatBoost": {
            "iterations": sp_randint(100, 500),
            "learning_rate": uniform(0.01, 0.3),
            "depth": sp_randint(3, 10),
            "l2_leaf_reg": sp_randint(1, 10),
        },
        "DecisionTree": {
            "max_depth": sp_randint(3, 20),
            "min_samples_split": sp_randint(2, 11),
            "min_samples_leaf": sp_randint(1, 10),
            "ccp_alpha": uniform(0.0, 0.1),
        },
        "RandomForest": {
            "n_estimators": sp_randint(50, 300),
            "max_depth": sp_randint(3, 20),
            "min_samples_split": sp_randint(2, 20),
            "min_samples_leaf": sp_randint(1, 10),
            "bootstrap": [True, False],
        },
        "HistGradientBoosting": {
            "max_iter": sp_randint(100, 400),
            "learning_rate": uniform(0.01, 0.3),
            "max_depth": sp_randint(3, 12),
            "l2_regularization": uniform(0.0, 1.0),
            "max_leaf_nodes": sp_randint(15, 63),
            "min_samples_leaf": sp_randint(10, 40),
        },
        "AdaBoost": {
            "n_estimators": sp_randint(50, 300),
            "learning_rate": uniform(0.01, 1.0),
        },
    }


def tune_all(X_train: np.ndarray, y_train: np.ndarray) -> tuple[dict, dict, dict]:
    """
    RandomizedSearchCV (macro-F1 scoring) for every base model.

    Returns (best_models, best_params, cv_fold_scores) where ``cv_fold_scores``
    holds the per-fold macro-F1 of each tuned model on the training set — the
    input to the Friedman / Nemenyi omnibus test in ``stats_tests``.
    """
    log = get_logger()
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    estimators = base_estimators()
    spaces = search_spaces()

    # Models that are already internally multi-threaded (they saturate the CPU
    # on a single fit) must NOT also be parallelised by the search, or nested
    # thread pools oversubscribe the cores and slow everything down by ~10x.
    # Single-threaded models let the search parallelise the CV folds instead.
    internally_parallel = {"RandomForest", "HistGradientBoosting",
                           "CatBoost", "XGBoost"}

    best_models, best_params, fold_scores = {}, {}, {}
    for name, est in estimators.items():
        search_jobs = 1 if name in internally_parallel else -1
        log.info("  Tuning %s (n_iter=%d, %d-fold macro-F1) ...",
                 name, config.TUNING_ITER, config.CV_FOLDS)
        rs = RandomizedSearchCV(
            est, spaces[name], n_iter=config.TUNING_ITER,
            scoring="f1_macro", cv=cv, random_state=config.RANDOM_STATE,
            n_jobs=search_jobs,
        )
        rs.fit(X_train, y_train)
        best_models[name] = rs.best_estimator_
        best_params[name] = rs.best_params_
        # per-fold scores of the best parameter set (for the omnibus test)
        idx = rs.best_index_
        fold_scores[name] = [
            rs.cv_results_[f"split{k}_test_score"][idx] for k in range(config.CV_FOLDS)
        ]
        log.info("    best macro-F1(CV)=%.4f", rs.best_score_)
    return best_models, best_params, fold_scores
