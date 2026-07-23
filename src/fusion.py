
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from . import config
from .features import FeatureBundle
from .io_utils import get_logger


class ViewSelector(BaseEstimator, TransformerMixin):
    """Select the column span of one view from the fused feature matrix."""

    def __init__(self, start: int, end: int):
        self.start = start
        self.end = end

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.start:self.end]


def build_stacking_model(bundle: FeatureBundle) -> StackingClassifier:
    rs = config.RANDOM_STATE
    v = bundle.views

    def routed(view_name: str, estimator) -> Pipeline:
        spec = v[view_name]
        return Pipeline([
            ("select", ViewSelector(spec.start, spec.end)),
            ("clf", estimator),
        ])

    base_learners = [
        ("lexical", routed("lexical",
                           LogisticRegression(max_iter=2000, class_weight="balanced",
                                              C=1.0, random_state=rs))),
        ("semantic", routed("semantic",
                            SVC(kernel="rbf", probability=True,
                                class_weight="balanced", random_state=rs))),
        ("affective", routed("affective",
                             RandomForestClassifier(n_estimators=300,
                                                    class_weight="balanced_subsample",
                                                    random_state=rs, n_jobs=-1))),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=rs)
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=2000, C=1.0,
                                           class_weight="balanced", random_state=rs),
        stack_method="predict_proba",
        cv=cv,
        n_jobs=-1,
        passthrough=False,
    )


def fit_stacking(bundle: FeatureBundle, y_train: np.ndarray) -> StackingClassifier:
    log = get_logger()
    log.info("Fitting multi-view late-fusion stacking ensemble ...")
    model = build_stacking_model(bundle)
    model.fit(bundle.X_train, y_train)
    log.info("  Stacking ensemble fitted (3 view-specific base learners + meta-learner).")
    return model
