from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.tokenize import word_tokenize
from wordcloud import STOPWORDS, WordCloud
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_curve)
from sklearn.preprocessing import label_binarize

from . import config
from .io_utils import savefig

sns.set_style("whitegrid")
_CLR = [config.PALETTE[c] for c in config.CLASS_NAMES]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Label reliability: VADER vs human
# ─────────────────────────────────────────────────────────────────────────────
def plot_label_reliability(study: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    cm = study["_cm"]
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="RdPu", ax=axes[0],
                xticklabels=[f"VADER\n{c}" for c in config.CLASS_NAMES],
                yticklabels=[f"Human\n{c}" for c in config.CLASS_NAMES],
                linewidths=0.5, linecolor="white", cbar_kws={"label": "row-normalised"})
    axes[0].set_title(
        f"Human ground truth vs VADER heuristic\n"
        f"agreement={study['vader_vs_human_accuracy']:.2f}, "
        f"$\\kappa$={study['vader_vs_human_cohen_kappa']:.2f}",
        fontweight="bold")

    comp = study["_compound"]
    human = study["_human_id"]
    for i, c in config.ID2LABEL.items():
        axes[1].hist(comp[human == i], bins=30, alpha=0.6,
                     color=config.PALETTE[c], label=f"Human {c}")
    axes[1].axvline(0.5, ls="--", c="green", lw=1.2)
    axes[1].axvline(-0.5, ls="--", c="red", lw=1.2)
    axes[1].set_xlabel("VADER compound score")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("VADER score distribution within each human class\n"
                      "(overlap = lexicon cannot separate human labels)",
                      fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    savefig("fig01_label_reliability_vader_vs_human.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset representativeness
# ─────────────────────────────────────────────────────────────────────────────
def plot_dataset_overview(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    counts = df["label"].value_counts().reindex(config.CLASS_NAMES)
    axes[0].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
                colors=_CLR, startangle=90, textprops={"fontsize": 11})
    axes[0].set_title("Human label distribution", fontweight="bold")

    lengths = df["title"].str.split().str.len()
    for c in config.CLASS_NAMES:
        sub = lengths[df["label"] == c]
        axes[1].hist(sub, bins=20, alpha=0.55, color=config.PALETTE[c], label=c)
    axes[1].set_xlabel("Headline length (words)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Headline length by class", fontweight="bold")
    axes[1].legend()

    # lexical diversity (type-token ratio) per class
    ttr = []
    for c in config.CLASS_NAMES:
        toks = " ".join(df[df["label"] == c]["clean"]).split()
        ttr.append(len(set(toks)) / max(len(toks), 1))
    axes[2].bar(config.CLASS_NAMES, ttr, color=_CLR, edgecolor="white")
    for i, v in enumerate(ttr):
        axes[2].text(i, v + 0.005, f"{v:.3f}", ha="center", fontweight="bold")
    axes[2].set_ylabel("Type-token ratio")
    axes[2].set_title("Lexical diversity by class", fontweight="bold")
    plt.tight_layout()
    savefig("fig02_dataset_overview.png")


def plot_wordclouds(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    cfg = dict(width=600, height=400, background_color="white", max_words=80,
               colormap="viridis", stopwords=STOPWORDS)
    for ax, c in zip(axes, config.CLASS_NAMES):
        text = " ".join(df[df["label"] == c]["clean"]) or "no data"
        ax.imshow(WordCloud(**cfg).generate(text), interpolation="bilinear")
        ax.set_title(f"{c} headlines", fontweight="bold")
        ax.axis("off")
    plt.suptitle("Word clouds by human-annotated sentiment", fontsize=15,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    savefig("fig03_wordclouds.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Feature engineering & balancing
# ─────────────────────────────────────────────────────────────────────────────
def plot_pca_variance(bundle) -> None:
    cum = bundle.pca_cumvar
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(cum) + 1), cum, color="darkorange", lw=2)
    ax.axhline(0.95, ls="--", c="red", label=f"95% ({bundle.n_pca} components)")
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("Lexical view: PCA cumulative explained variance", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    savefig("fig04_pca_variance.png")


def plot_balancing(dist: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    titles = ["Before oversampling", "After ADASYN", "After SMOTE"]
    for ax, key, title in zip(axes, ["before", "adasyn", "smote"], titles):
        d = dist[key]
        classes = [config.ID2LABEL[k] for k in sorted(d)]
        counts = [d[k] for k in sorted(d)]
        bars = ax.bar(classes, counts, color=_CLR, edgecolor="white")
        for b, cnt in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, str(cnt),
                    ha="center", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Training samples")
    plt.suptitle("Training-set class balance before/after oversampling",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("fig05_class_balancing.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. View ablation
# ─────────────────────────────────────────────────────────────────────────────
def plot_view_ablation(ablation_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = ablation_df["Configuration"].tolist()
    vals = ablation_df["Macro_F1"].tolist()
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(vals)))
    bars = ax.bar(labels, vals, color=colors, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004,
                f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_title("Ablation: contribution of each representation view (XGBoost)",
                 fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    savefig("fig06_view_ablation.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Model comparison with bootstrap CIs
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_ci(ci_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    d = ci_df.sort_values("Macro_F1")
    y = np.arange(len(d))
    err = [d["Macro_F1"] - d["CI95_low"], d["CI95_high"] - d["Macro_F1"]]
    ax.errorbar(d["Macro_F1"], y, xerr=err, fmt="o", color="#2c3e50",
                ecolor="#e74c3c", elinewidth=2, capsize=5, markersize=8)
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.text(r["CI95_high"] + 0.005, yi,
                f"{r['Macro_F1']:.3f} [{r['CI95_low']:.3f}, {r['CI95_high']:.3f}]",
                va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(d["Model"])
    ax.set_xlabel("Test macro-F1 (bootstrap 95% CI)")
    ax.set_title("Model comparison with 95% confidence intervals", fontweight="bold")
    ax.set_xlim(right=min(1.05, d["CI95_high"].max() + 0.15))
    plt.tight_layout()
    savefig("fig07_model_comparison_ci.png")


def plot_significance_matrix(nemenyi: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(nemenyi, annot=True, fmt=".3f", cmap="RdYlGn_r", vmin=0, vmax=1,
                linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Nemenyi p-value"})
    ax.set_title("Nemenyi post-hoc p-values (Friedman across CV folds)\n"
                 "p<0.05 = significant difference", fontweight="bold")
    plt.tight_layout()
    savefig("fig08_nemenyi_significance.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Confusion matrices, ROC, PR
# ─────────────────────────────────────────────────────────────────────────────
def _grid(n):
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5.5 * nrows))
    return fig, np.atleast_1d(axes).flatten(), n


def plot_confusion_all(predictions: dict, y_test: np.ndarray) -> None:
    fig, axes, n = _grid(len(predictions))
    for idx, (name, y_pred) in enumerate(predictions.items()):
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        cmn = cm / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", ax=axes[idx],
                    xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
                    linewidths=0.5, linecolor="white", cbar=False)
        axes[idx].set_title(name, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("True")
    for e in range(n, len(axes)):
        axes[e].set_visible(False)
    plt.suptitle("Confusion matrices — all models (counts + row-normalised colour)",
                 fontsize=14, fontweight="bold", y=1.0)
    plt.tight_layout()
    savefig("fig09_confusion_all.png")


def plot_roc_all(proba: dict, y_test: np.ndarray) -> None:
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    models = {k: v for k, v in proba.items() if v is not None}
    fig, axes, n = _grid(len(models))
    for idx, (name, score) in enumerate(models.items()):
        for i, c in config.ID2LABEL.items():
            fpr, tpr, _ = roc_curve(y_bin[:, i], score[:, i])
            axes[idx].plot(fpr, tpr, color=config.PALETTE[c], lw=2,
                           label=f"{c} (AUC={auc(fpr, tpr):.3f})")
        axes[idx].plot([0, 1], [0, 1], "k--", alpha=0.4)
        axes[idx].set_title(f"ROC — {name}", fontweight="bold")
        axes[idx].set_xlabel("FPR"); axes[idx].set_ylabel("TPR")
        axes[idx].legend(fontsize=8, loc="lower right")
    for e in range(n, len(axes)):
        axes[e].set_visible(False)
    plt.suptitle("ROC curves (one-vs-rest)", fontsize=14, fontweight="bold", y=1.0)
    plt.tight_layout()
    savefig("fig10_roc_all.png")


def plot_pr_all(proba: dict, y_test: np.ndarray) -> None:
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    models = {k: v for k, v in proba.items() if v is not None}
    fig, axes, n = _grid(len(models))
    for idx, (name, score) in enumerate(models.items()):
        for i, c in config.ID2LABEL.items():
            prec, rec, _ = precision_recall_curve(y_bin[:, i], score[:, i])
            ap = average_precision_score(y_bin[:, i], score[:, i])
            axes[idx].plot(rec, prec, color=config.PALETTE[c], lw=2,
                           label=f"{c} (AP={ap:.3f})")
        axes[idx].set_title(f"PR — {name}", fontweight="bold")
        axes[idx].set_xlabel("Recall"); axes[idx].set_ylabel("Precision")
        axes[idx].legend(fontsize=8, loc="lower left")
    for e in range(n, len(axes)):
        axes[e].set_visible(False)
    plt.suptitle("Precision-Recall curves (minority-class focus)", fontsize=14,
                 fontweight="bold", y=1.0)
    plt.tight_layout()
    savefig("fig11_pr_all.png")


def plot_per_class_f1(per_class_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    pivot = per_class_df.pivot(index="Model", columns="Class", values="F1")
    pivot = pivot[config.CLASS_NAMES]
    pivot.plot(kind="barh", ax=ax, color=_CLR, edgecolor="white", width=0.75)
    ax.set_xlabel("Per-class F1")
    ax.set_title("Per-class F1 across models (minority-class performance)",
                 fontweight="bold")
    ax.legend(title="Class")
    plt.tight_layout()
    savefig("fig12_per_class_f1.png")
