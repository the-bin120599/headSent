#!/usr/bin/env python
"""
=============================================================================
Sentiment Analysis of Bangladeshi English News Headlines
A Human-Annotated Benchmark and Multi-View Fusion Framework
=============================================================================
Orchestrator. Runs the full study end-to-end and writes every table, figure
and log under ./outputs/.

    python run_pipeline.py                 # full run (GPU transformer included)
    python run_pipeline.py --fast          # quick smoke test (small budgets)
    python run_pipeline.py --skip-transformer

Contributions exercised by this pipeline:
  C1  Human-annotated labels replace VADER as the training target.
  C2  Lexicon-vs-human reliability study quantifying VADER's validity.
  C3  Multi-view (lexical+semantic+affective) fusion + stacking ensemble.
  C4  DistilBERT transfer-learning transformer baseline.
  C5  Statistical significance testing (bootstrap CI, McNemar, Friedman).
  C6  Comprehensive per-class metrics, PR curves, minority-class focus.
  C7  Dataset representativeness / bias analysis + richer figures.
=============================================================================
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config
from src.io_utils import checkpoint, savecsv, savejson, section, setup_logging
from src.preprocessing import ensure_nltk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fast", action="store_true", help="small budgets for a smoke test")
    p.add_argument("--skip-transformer", action="store_true", help="skip DistilBERT")
    return p.parse_args()


def run_view_ablation(bundle, y_train, y_test, resample):
    """Isolate the contribution of each representation view (XGBoost + ADASYN)."""
    from xgboost import XGBClassifier
    from src.evaluation import macro_f1
    from src.io_utils import get_logger
    log = get_logger()

    configs = {
        "Lexical view": ["lexical"],
        "Semantic only": ["semantic"],
        "Affective only": ["affective"],
        "Lexical + Semantic": ["lexical", "semantic"],
        "Lexical + Affective": ["lexical", "affective"],
        "All views (fusion)": ["lexical", "semantic", "affective"],
    }
    rows = []
    for name, views in configs.items():
        Xtr = bundle.subset(views, "train")
        Xte = bundle.subset(views, "test")
        Xtr_r, ytr_r = resample(Xtr, y_train, "adasyn")
        clf = XGBClassifier(random_state=config.RANDOM_STATE, verbosity=0,
                            eval_metric="mlogloss")
        clf.fit(Xtr_r, ytr_r)
        f1 = macro_f1(y_test, clf.predict(Xte))
        rows.append({"Configuration": name, "Views": "+".join(views),
                     "N_features": Xtr.shape[1], "Macro_F1": round(f1, 4)})
        log.info("  %-28s macro-F1=%.4f", name, f1)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.fast:
        config.TUNING_ITER = 4
        config.BOOTSTRAP_ROUNDS = 300
        config.TRANSFORMER_EPOCHS = 1
        config.CV_FOLDS = 5
        # Fast-mode artifacts use smaller budgets, so keep them in a separate
        # cache dir; a full run must never resume from a --fast checkpoint.
        # (Mutate the shared PATHS object in place so io_utils sees the change.)
        config.PATHS.checkpoints = config.PATHS.base / "checkpoints" / "fast"
        config.PATHS.checkpoints.mkdir(parents=True, exist_ok=True)

    log = setup_logging()
    ensure_nltk()

    # ── imports that depend on nltk/heavy libs, after setup ──────────────────
    from src import balancing, evaluation, stats_tests, visualization
    from src.data_loader import load_dataset
    from src.features import build_feature_bundle
    from src.fusion import fit_stacking
    from src.labeling_study import run_reliability_study
    from src.models import tune_all

    # ── C1: human-annotated corpus ───────────────────────────────────────────
    section("STEP 1 — Load human-annotated corpus (C1)")
    ds = checkpoint("step1_dataset", load_dataset)
    savecsv(ds.df[["title", "label", "target"]], "corpus_prepared.csv")

    # ── C2: VADER vs human reliability study ─────────────────────────────────
    section("STEP 2 — Lexicon-vs-human label reliability (C2)")
    study = checkpoint("step2_reliability", lambda: run_reliability_study(ds.df))
    visualization.plot_label_reliability(study)

    # ── C7: dataset representativeness ───────────────────────────────────────
    section("STEP 3 — Dataset representativeness & EDA (C7)")
    visualization.plot_dataset_overview(ds.df)
    visualization.plot_wordclouds(ds.df)
    dist_tbl = ds.df["label"].value_counts().reindex(config.CLASS_NAMES)
    savecsv(dist_tbl.rename_axis("Class").reset_index(name="Count"),
            "table1_class_distribution.csv")

    # ── C3: multi-view features ──────────────────────────────────────────────
    section("STEP 4 — Multi-view feature construction (C3)")
    bundle = checkpoint("step4_features", lambda: build_feature_bundle(ds))
    visualization.plot_pca_variance(bundle)

    # ── balancing ────────────────────────────────────────────────────────────
    section("STEP 5 — Class balancing (ADASYN / SMOTE)")
    y_train, y_test = ds.y_train, ds.y_test
    dist = checkpoint("step5_balance_dist",
                      lambda: balancing.compare(bundle.X_train, y_train))
    visualization.plot_balancing(dist)
    X_train_res, y_train_res = checkpoint(
        "step5_resample", lambda: balancing.resample(bundle.X_train, y_train, "adasyn"))

    # ── ablation ─────────────────────────────────────────────────────────────
    section("STEP 6 — View ablation study (C3 novelty evidence)")
    ablation_df = checkpoint(
        "step6_ablation",
        lambda: run_view_ablation(bundle, y_train, y_test, balancing.resample))
    savecsv(ablation_df, "table2_view_ablation.csv")
    visualization.plot_view_ablation(ablation_df)

    # ── classical models: tune on fused + ADASYN features ────────────────────
    section("STEP 7 — Hyper-parameter tuning of classical models")
    best_models, best_params, fold_scores = checkpoint(
        "step7_tuning", lambda: tune_all(X_train_res, y_train_res))
    savejson(best_params, "best_hyperparameters.json")

    # Predictions are cheap to recompute from the cached models, so they live
    # outside the checkpoint and always reflect the current test matrix.
    predictions: dict[str, np.ndarray] = {}
    proba: dict[str, np.ndarray | None] = {}
    for name, model in best_models.items():
        predictions[name] = model.predict(bundle.X_test)
        proba[name] = model.predict_proba(bundle.X_test)

    # ── C3: multi-view stacking ensemble ─────────────────────────────────────
    section("STEP 8 — Multi-view late-fusion stacking ensemble (C3)")
    stack = checkpoint("step8_stacking", lambda: fit_stacking(bundle, y_train))
    predictions["MultiViewStacking"] = stack.predict(bundle.X_test)
    proba["MultiViewStacking"] = stack.predict_proba(bundle.X_test)

    # ── C4: DistilBERT ───────────────────────────────────────────────────────
    if not args.skip_transformer:
        section("STEP 9 — DistilBERT transfer-learning baseline (C4)")
        from src.transformer_baseline import train_distilbert
        out = checkpoint("step9_distilbert", lambda: train_distilbert(ds))
        if out is not None:
            predictions["DistilBERT"], proba["DistilBERT"] = out

    # ── C6: comprehensive evaluation ─────────────────────────────────────────
    section("STEP 10 — Comprehensive evaluation (C6)")
    summary = evaluation.summarise(predictions, y_test)
    log.info("\nModel summary (sorted by macro-F1):\n%s", summary.to_string(index=False))
    savecsv(summary, "table3_model_summary.csv")

    per_class = evaluation.per_class_table(predictions, y_test)
    savecsv(per_class, "table4_per_class_metrics.csv")
    visualization.plot_per_class_f1(per_class)

    best_name = summary.iloc[0]["Model"]
    log.info("\nBest model: %s", best_name)
    log.info("\nClassification report (%s):\n%s", best_name,
             evaluation.best_model_report(predictions, y_test, best_name))

    # ── C5: statistical significance ─────────────────────────────────────────
    section("STEP 11 — Statistical significance testing (C5)")
    ci_df = checkpoint("step11_bootstrap_ci",
                       lambda: stats_tests.bootstrap_ci(predictions, y_test))
    log.info("\nBootstrap 95%% CI on macro-F1:\n%s", ci_df.to_string(index=False))
    savecsv(ci_df, "table5_bootstrap_ci.csv")
    visualization.plot_model_ci(ci_df)

    mcnemar_df = stats_tests.mcnemar_vs_best(predictions, y_test, best_name)
    savecsv(mcnemar_df, "table6_mcnemar_vs_best.csv")

    omnibus, nemenyi = stats_tests.friedman_nemenyi(fold_scores)
    savejson(omnibus, "friedman_omnibus.json")
    savecsv(nemenyi.reset_index(names="Model"), "table7_nemenyi_pvalues.csv")
    visualization.plot_significance_matrix(nemenyi)

    # ── figures depending on all predictions ─────────────────────────────────
    section("STEP 12 — Diagnostic figures")
    visualization.plot_confusion_all(predictions, y_test)
    visualization.plot_roc_all(proba, y_test)
    visualization.plot_pr_all(proba, y_test)

    # ── final ────────────────────────────────────────────────────────────────
    section("DONE — outputs written under ./outputs/")
    log.info("Best model: %s (macro-F1=%.4f, accuracy=%.4f)",
             best_name, summary.iloc[0]["Macro_F1"], summary.iloc[0]["Accuracy"])
    log.info("VADER-vs-human kappa was %.3f — motivating human supervision (C2).",
             study["vader_vs_human_cohen_kappa"])


if __name__ == "__main__":
    main()
