"""
-----------------------------------------------------------------------------
HOW TO RUN IN COLAB
-----------------------------------------------------------------------------
1. Runtime -> Change runtime type -> Hardware accelerator -> GPU  (recommended).
2. Upload `main.py` and the CSV `sentiment_datasetv374 - v374_annotation.csv`
   (drag into the Files panel, or the script will prompt an upload).
3. In a cell run one of:

       !python main.py                 # full run (GPU transformer included)
       !python main.py --fast          # quick smoke test (small budgets)
       !python main.py --skip-transformer

   ...or simply paste this file into a cell and it will run `main()`.
=============================================================================
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


# ═════════════════════════════════════════════════════════════════════════════
# 0. DEPENDENCY BOOTSTRAP  (Colab-friendly: install only what's missing)
# ═════════════════════════════════════════════════════════════════════════════
def _ensure_deps() -> None:
    """Install any missing third-party packages in a single pip call."""
    # (import name, pip spec). Colab usually ships numpy/pandas/sklearn/torch/
    # transformers/matplotlib/seaborn/nltk/xgboost/statsmodels already.
    required = [
        ("numpy", "numpy>=1.26,<2.2"),
        ("pandas", "pandas>=2.1"),
        ("scipy", "scipy>=1.11"),
        ("sklearn", "scikit-learn>=1.4"),
        ("imblearn", "imbalanced-learn>=0.12"),
        ("xgboost", "xgboost>=2.0"),
        ("catboost", "catboost>=1.2"),
        ("torch", "torch>=2.2"),
        ("transformers", "transformers>=4.40"),
        ("sentence_transformers", "sentence-transformers>=2.7"),
        ("accelerate", "accelerate>=0.29"),
        ("nltk", "nltk>=3.8"),
        ("wordcloud", "wordcloud>=1.9"),
        ("statsmodels", "statsmodels>=0.14"),
        ("scikit_posthocs", "scikit-posthocs>=0.9"),
        ("matplotlib", "matplotlib>=3.8"),
        ("seaborn", "seaborn>=0.13"),
    ]
    missing = []
    for mod, spec in required:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(spec)
    if missing:
        print(f"[setup] installing {len(missing)} missing package(s): "
              f"{', '.join(missing)}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing],
                       check=True)
        print("[setup] dependency install complete.", flush=True)


if os.environ.get("SA_SKIP_INSTALL") != "1":
    _ensure_deps()

# Heavy imports (safe now that deps exist). Kept module-level for speed/clarity.
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # headless: write PNGs, never try to open a window
import matplotlib.pyplot as plt
import seaborn as sns


# ═════════════════════════════════════════════════════════════════════════════
# 1. CONFIG   (was src/config.py — exposed as a namespace so `config.X` works)
# ═════════════════════════════════════════════════════════════════════════════
class _Config:
    RANDOM_STATE = 42

    DATA_PATH = "sentiment_datasetv374 - v374_annotation.csv"
    TEXT_COL = "title"
    LABEL_COL = "sentiment"

    CLASS_NAMES = ["Negative", "Neutral", "Positive"]
    LABEL2ID = {c: i for i, c in enumerate(CLASS_NAMES)}
    ID2LABEL = {i: c for c, i in LABEL2ID.items()}

    TEST_SIZE = 0.30
    VAL_SIZE = 0.15

    TFIDF_MAX_FEATURES = 2000
    TFIDF_NGRAM_RANGE = (1, 2)
    PCA_VARIANCE_TARGET = 0.95
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    CV_FOLDS = 10
    TUNING_ITER = 25

    BOOTSTRAP_ROUNDS = 2000
    ALPHA = 0.05

    TRANSFORMER_MODEL = "distilbert-base-uncased"
    TRANSFORMER_EPOCHS = 6
    TRANSFORMER_BATCH = 16
    TRANSFORMER_LR = 2e-5
    TRANSFORMER_MAX_LEN = 64

    PALETTE = {"Negative": "#3498db", "Neutral": "#2ecc71", "Positive": "#e74c3c"}


config = _Config()


@dataclass
class Paths:
    base: Path = Path("outputs")
    logs: Path = field(init=False)
    csv: Path = field(init=False)
    images: Path = field(init=False)
    models: Path = field(init=False)

    def __post_init__(self) -> None:
        self.logs = self.base / "logs"
        self.csv = self.base / "csv"
        self.images = self.base / "images"
        self.models = self.base / "models"

    def make(self) -> "Paths":
        for d in (self.logs, self.csv, self.images, self.models):
            d.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths().make()


# ═════════════════════════════════════════════════════════════════════════════
# 2. IO UTILS   (was src/io_utils.py)
# ═════════════════════════════════════════════════════════════════════════════
_LOGGER_NAME = "sa"


def setup_logging() -> logging.Logger:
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


# ═════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING   (was src/preprocessing.py)
# ═════════════════════════════════════════════════════════════════════════════
def ensure_nltk() -> None:
    import nltk
    for resource in ("stopwords", "punkt", "punkt_tab", "wordnet", "vader_lexicon"):
        nltk.download(resource, quiet=True)


_LEMMATIZER = None
_NON_ALNUM = re.compile(r"[^a-zA-Z0-9\s]")
_STOPWORDS = None


def clean_text(text: str) -> str:
    """Lower-case, strip punctuation, tokenise, lemmatise, drop stop-words."""
    global _LEMMATIZER, _STOPWORDS
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    if _LEMMATIZER is None:
        _LEMMATIZER = WordNetLemmatizer()
    if _STOPWORDS is None:
        _STOPWORDS = set(stopwords.words("english"))
    if not isinstance(text, str):
        return ""
    text = _NON_ALNUM.sub("", text.lower())
    tokens = word_tokenize(text)
    return " ".join(_LEMMATIZER.lemmatize(t) for t in tokens if t not in _STOPWORDS)


# ═════════════════════════════════════════════════════════════════════════════
# 4. DATA LOADER   (was src/data_loader.py, + Colab dataset auto-discovery)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Dataset:
    df: pd.DataFrame
    train_idx: np.ndarray
    val_idx: np.ndarray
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


def _resolve_data_path() -> str:
    """Find the dataset CSV; on Colab prompt an upload if it isn't present."""
    log = get_logger()
    if os.path.exists(config.DATA_PATH):
        return config.DATA_PATH

    # try common alternatives / any annotation csv in the working tree
    candidates = (glob.glob("*annotation*.csv") + glob.glob("**/*annotation*.csv",
                  recursive=True) + glob.glob("sentiment*csv"))
    candidates = [c for c in candidates if os.path.isfile(c)]
    if candidates:
        log.info("Dataset auto-located: %s", candidates[0])
        return candidates[0]

    # Colab upload fallback
    try:
        from google.colab import files  # type: ignore
        log.info("Dataset not found. Please upload the annotation CSV ...")
        uploaded = files.upload()
        if uploaded:
            name = next(iter(uploaded))
            log.info("Uploaded: %s", name)
            return name
    except Exception:
        pass

    raise FileNotFoundError(
        f"Could not find '{config.DATA_PATH}'. Upload it to the Colab Files "
        f"panel (or set config.DATA_PATH) and re-run."
    )


def _normalise_label(raw):
    if not isinstance(raw, str):
        return None
    key = raw.strip().capitalize()
    return key if key in config.LABEL2ID else None


def load_dataset() -> Dataset:
    from sklearn.model_selection import train_test_split
    log = get_logger()
    path = _resolve_data_path()
    df = pd.read_csv(path)
    log.info("Raw annotated file: %d rows, columns=%s", len(df), list(df.columns))

    df = df.rename(columns={config.TEXT_COL: "title", config.LABEL_COL: "sentiment"})
    df = df[["title", "sentiment"]].copy()

    df["label"] = df["sentiment"].apply(_normalise_label)
    bad = int(df["label"].isna().sum())
    if bad:
        log.info("Dropped %d rows with unmappable labels.", bad)
    df = df.dropna(subset=["label"])

    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"] != ""]
    before = len(df)
    df = df.drop_duplicates(subset=["title", "label"])
    log.info("Removed %d exact duplicate (title,label) rows.", before - len(df))

    df["clean"] = df["title"].apply(clean_text)
    blank = df["clean"].str.strip() == ""
    if blank.any():
        log.info("Dropped %d rows blank after cleaning (non-English / symbols).",
                 int(blank.sum()))
    df = df[~blank].reset_index(drop=True)

    df["target"] = df["label"].map(config.LABEL2ID).astype(int)

    log.info("Final corpus: %d headlines.", len(df))
    log.info("Class counts: %s",
             {config.ID2LABEL[k]: int(v)
              for k, v in sorted(df["target"].value_counts().items())})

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


# ═════════════════════════════════════════════════════════════════════════════
# 5. FEATURES   (was src/features.py)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class ViewSpec:
    name: str
    start: int
    end: int

    @property
    def slice(self) -> slice:
        return slice(self.start, self.end)


@dataclass
class FeatureBundle:
    X_train: np.ndarray
    X_test: np.ndarray
    views: dict
    tfidf_vocab: np.ndarray
    pca: object
    n_pca: int
    pca_cumvar: np.ndarray

    def view_matrix(self, which: str, split: str = "train") -> np.ndarray:
        X = self.X_train if split == "train" else self.X_test
        return X[:, self.views[which].slice]

    def subset(self, view_names, split: str = "train") -> np.ndarray:
        return np.hstack([self.view_matrix(v, split) for v in view_names])


def _build_lexical(train_text, test_text):
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import MinMaxScaler
    log = get_logger()
    tfidf = TfidfVectorizer(max_features=config.TFIDF_MAX_FEATURES,
                            ngram_range=config.TFIDF_NGRAM_RANGE)
    tr = tfidf.fit_transform(train_text).toarray()
    te = tfidf.transform(test_text).toarray()

    pca_full = PCA(random_state=config.RANDOM_STATE).fit(tr)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n = int(np.argmax(cum >= config.PCA_VARIANCE_TARGET) + 1)
    log.info("  Lexical: TF-IDF %d dims -> PCA %d dims (%.0f%% variance)",
             tr.shape[1], n, config.PCA_VARIANCE_TARGET * 100)

    pca = PCA(n_components=n, random_state=config.RANDOM_STATE).fit(tr)
    tr_p, te_p = pca.transform(tr), pca.transform(te)
    scaler = MinMaxScaler().fit(tr_p)
    return (scaler.transform(tr_p), scaler.transform(te_p),
            tfidf.get_feature_names_out(), pca, n, pca_full)


def _build_semantic(train_raw, test_raw):
    from sklearn.preprocessing import MinMaxScaler
    log = get_logger()
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBEDDING_MODEL)
        tr = np.asarray(model.encode(list(train_raw), show_progress_bar=False,
                                     normalize_embeddings=True))
        te = np.asarray(model.encode(list(test_raw), show_progress_bar=False,
                                     normalize_embeddings=True))
        log.info("  Semantic: %s -> %d-d embeddings", config.EMBEDDING_MODEL, tr.shape[1])
    except Exception as exc:
        log.warning("  Semantic view unavailable (%s); using char n-gram SVD fallback.", exc)
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer as TV
        vec = TV(analyzer="char_wb", ngram_range=(2, 4), max_features=3000)
        trc = vec.fit_transform(train_raw)
        tec = vec.transform(test_raw)
        svd = TruncatedSVD(n_components=128, random_state=config.RANDOM_STATE).fit(trc)
        tr, te = svd.transform(trc), svd.transform(tec)
    scaler = MinMaxScaler().fit(tr)
    return scaler.transform(tr), scaler.transform(te)


def _affective_row(raw: str, sia):
    s = sia.polarity_scores(raw)
    words = raw.split()
    n_chars = max(len(raw), 1)
    n_upper = sum(1 for c in raw if c.isupper())
    return [
        s["neg"], s["neu"], s["pos"], s["compound"],
        len(raw), len(words),
        np.mean([len(w) for w in words]) if words else 0.0,
        n_upper / n_chars,
        raw.count("!"), raw.count("?"),
        sum(c.isdigit() for c in raw),
    ]


def _build_affective(train_raw, test_raw):
    from nltk.sentiment import SentimentIntensityAnalyzer
    from sklearn.preprocessing import MinMaxScaler
    sia = SentimentIntensityAnalyzer()
    tr = np.array([_affective_row(t, sia) for t in train_raw], dtype=float)
    te = np.array([_affective_row(t, sia) for t in test_raw], dtype=float)
    scaler = MinMaxScaler().fit(tr)
    get_logger().info("  Affective: %d hand-crafted signals", tr.shape[1])
    return scaler.transform(tr), scaler.transform(te)


def build_feature_bundle(dataset) -> FeatureBundle:
    log = get_logger()
    log.info("Building multi-view features ...")
    tr_clean = dataset.train["clean"]
    te_clean = dataset.test["clean"]
    tr_raw = dataset.train["title"]
    te_raw = dataset.test["title"]

    lex_tr, lex_te, vocab, pca, n_pca, pca_full = _build_lexical(tr_clean, te_clean)
    pca_cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    sem_tr, sem_te = _build_semantic(tr_raw, te_raw)
    aff_tr, aff_te = _build_affective(tr_raw, te_raw)

    blocks_tr = [lex_tr, sem_tr, aff_tr]
    blocks_te = [lex_te, sem_te, aff_te]
    names = ["lexical", "semantic", "affective"]

    views, cursor = {}, 0
    for name, blk in zip(names, blocks_tr):
        views[name] = ViewSpec(name, cursor, cursor + blk.shape[1])
        cursor += blk.shape[1]

    X_train = np.hstack(blocks_tr)
    X_test = np.hstack(blocks_te)
    log.info("Fused feature matrix: train=%s test=%s (lexical=%d, semantic=%d, affective=%d)",
             X_train.shape, X_test.shape, lex_tr.shape[1], sem_tr.shape[1], aff_tr.shape[1])
    return FeatureBundle(X_train, X_test, views, vocab, pca, n_pca, pca_cumvar)


# ═════════════════════════════════════════════════════════════════════════════
# 6. BALANCING   (was src/balancing.py)
# ═════════════════════════════════════════════════════════════════════════════
def resample(X: np.ndarray, y: np.ndarray, method: str = "adasyn"):
    from imblearn.over_sampling import ADASYN, SMOTE
    log = get_logger()
    sampler = (ADASYN(random_state=config.RANDOM_STATE) if method == "adasyn"
               else SMOTE(random_state=config.RANDOM_STATE))
    Xr, yr = sampler.fit_resample(X, y)
    log.info("  %s: %s -> %s", method.upper(), dict(Counter(y)), dict(Counter(yr)))
    return Xr, yr


def compare(X: np.ndarray, y: np.ndarray) -> dict:
    _, y_ada = resample(X, y, "adasyn")
    _, y_smo = resample(X, y, "smote")
    return {"before": dict(Counter(y)), "adasyn": dict(Counter(y_ada)),
            "smote": dict(Counter(y_smo))}


# ═════════════════════════════════════════════════════════════════════════════
# 7. LABELING STUDY   (was src/labeling_study.py)
# ═════════════════════════════════════════════════════════════════════════════
_POS_THRESHOLD = 0.5
_NEG_THRESHOLD = -0.5


def vader_label(compound: float) -> str:
    if compound >= _POS_THRESHOLD:
        return "Positive"
    if compound <= _NEG_THRESHOLD:
        return "Negative"
    return "Neutral"


def run_reliability_study(df: pd.DataFrame) -> dict:
    from nltk.sentiment import SentimentIntensityAnalyzer
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
    log = get_logger()
    sia = SentimentIntensityAnalyzer()

    compound = df["clean"].apply(lambda t: sia.polarity_scores(t)["compound"])
    vader_lab = compound.apply(vader_label)
    vader_id = vader_lab.map(config.LABEL2ID).to_numpy()
    human_id = df["target"].to_numpy()

    kappa = cohen_kappa_score(human_id, vader_id)
    agreement = float((vader_id == human_id).mean())
    macro_f1_v = f1_score(human_id, vader_id, average="macro")
    cm = confusion_matrix(human_id, vader_id, labels=[0, 1, 2])

    per_class = {}
    for i, name in config.ID2LABEL.items():
        mask = human_id == i
        per_class[name] = float((vader_id[mask] == i).mean()) if mask.any() else 0.0

    log.info("VADER vs HUMAN  ── accuracy=%.3f  macro-F1=%.3f  Cohen's kappa=%.3f",
             agreement, macro_f1_v, kappa)
    log.info("  Interpretation: kappa in [0.21,0.40]=fair, [0.41,0.60]=moderate.")
    for name, rec in per_class.items():
        log.info("  VADER recall on human-%s: %.3f", name, rec)

    result = {
        "vader_vs_human_accuracy": round(agreement, 4),
        "vader_vs_human_macro_f1": round(macro_f1_v, 4),
        "vader_vs_human_cohen_kappa": round(kappa, 4),
        "vader_per_class_recall": {k: round(v, 4) for k, v in per_class.items()},
        "n": int(len(df)),
    }
    savejson(result, "label_reliability_vader_vs_human.json")

    cm_df = pd.DataFrame(cm,
                         index=[f"human_{c}" for c in config.CLASS_NAMES],
                         columns=[f"vader_{c}" for c in config.CLASS_NAMES])
    savecsv(cm_df.reset_index(), "table_vader_vs_human_confusion.csv")

    result["_cm"] = cm
    result["_compound"] = compound.to_numpy()
    result["_vader_id"] = vader_id
    result["_human_id"] = human_id
    return result


# ═════════════════════════════════════════════════════════════════════════════
# 8. MODELS   (was src/models.py)
# ═════════════════════════════════════════════════════════════════════════════
def base_estimators() -> dict:
    from sklearn.ensemble import (AdaBoostClassifier,
                                  HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.tree import DecisionTreeClassifier
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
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
    from scipy.stats import randint as sp_randint
    from scipy.stats import uniform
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


def tune_all(X_train: np.ndarray, y_train: np.ndarray):
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
    log = get_logger()
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    estimators = base_estimators()
    spaces = search_spaces()
    internally_parallel = {"RandomForest", "HistGradientBoosting", "CatBoost", "XGBoost"}

    best_models, best_params, fold_scores = {}, {}, {}
    for name, est in estimators.items():
        search_jobs = 1 if name in internally_parallel else -1
        log.info("  Tuning %s (n_iter=%d, %d-fold macro-F1) ...",
                 name, config.TUNING_ITER, config.CV_FOLDS)
        rs = RandomizedSearchCV(est, spaces[name], n_iter=config.TUNING_ITER,
                                scoring="f1_macro", cv=cv,
                                random_state=config.RANDOM_STATE, n_jobs=search_jobs)
        rs.fit(X_train, y_train)
        best_models[name] = rs.best_estimator_
        best_params[name] = rs.best_params_
        idx = rs.best_index_
        fold_scores[name] = [rs.cv_results_[f"split{k}_test_score"][idx]
                             for k in range(config.CV_FOLDS)]
        log.info("    best macro-F1(CV)=%.4f", rs.best_score_)
    return best_models, best_params, fold_scores


# ═════════════════════════════════════════════════════════════════════════════
# 9. FUSION   (was src/fusion.py)
# ═════════════════════════════════════════════════════════════════════════════
def _make_view_selector():
    from sklearn.base import BaseEstimator, TransformerMixin

    class ViewSelector(BaseEstimator, TransformerMixin):
        def __init__(self, start=0, end=0):
            self.start = start
            self.end = end

        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return X[:, self.start:self.end]

    return ViewSelector


def build_stacking_model(bundle: FeatureBundle):
    from sklearn.ensemble import RandomForestClassifier, StackingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.svm import SVC
    ViewSelector = _make_view_selector()
    rs = config.RANDOM_STATE
    v = bundle.views

    def routed(view_name, estimator):
        spec = v[view_name]
        return Pipeline([("select", ViewSelector(spec.start, spec.end)),
                         ("clf", estimator)])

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
        stack_method="predict_proba", cv=cv, n_jobs=-1, passthrough=False)


def fit_stacking(bundle: FeatureBundle, y_train: np.ndarray):
    log = get_logger()
    log.info("Fitting multi-view late-fusion stacking ensemble ...")
    model = build_stacking_model(bundle)
    model.fit(bundle.X_train, y_train)
    log.info("  Stacking ensemble fitted (3 view-specific base learners + meta-learner).")
    return model


# ═════════════════════════════════════════════════════════════════════════════
# 10. EVALUATION   (was src/evaluation.py)
# ═════════════════════════════════════════════════════════════════════════════
def summarise(predictions: dict, y_test: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import (accuracy_score, classification_report,
                                 cohen_kappa_score)
    rows = []
    for name, y_pred in predictions.items():
        rep = classification_report(y_test, y_pred, target_names=config.CLASS_NAMES,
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


def per_class_table(predictions: dict, y_test: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix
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


def best_model_report(predictions: dict, y_test: np.ndarray, best_name: str) -> str:
    from sklearn.metrics import classification_report
    return classification_report(y_test, predictions[best_name],
                                 target_names=config.CLASS_NAMES, zero_division=0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


# ═════════════════════════════════════════════════════════════════════════════
# 11. STATISTICAL TESTS   (was src/stats_tests.py)
# ═════════════════════════════════════════════════════════════════════════════
def bootstrap_ci(predictions: dict, y_test: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = len(y_test)
    idx_boot = [rng.integers(0, n, n) for _ in range(config.BOOTSTRAP_ROUNDS)]
    rows = []
    for name, y_pred in predictions.items():
        scores = np.array([f1_score(y_test[b], y_pred[b], average="macro",
                                    zero_division=0) for b in idx_boot])
        lo, hi = np.percentile(scores, [2.5, 97.5])
        rows.append({
            "Model": name,
            "Macro_F1": round(f1_score(y_test, y_pred, average="macro",
                                       zero_division=0), 4),
            "CI95_low": round(lo, 4),
            "CI95_high": round(hi, 4),
            "CI_width": round(hi - lo, 4),
        })
    return pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)


def mcnemar_vs_best(predictions: dict, y_test: np.ndarray, best_name: str) -> pd.DataFrame:
    from statsmodels.stats.contingency_tables import mcnemar
    log = get_logger()
    best_correct = predictions[best_name] == y_test
    rows = []
    for name, y_pred in predictions.items():
        if name == best_name:
            continue
        other_correct = y_pred == y_test
        n01 = int(np.sum(best_correct & ~other_correct))
        n10 = int(np.sum(~best_correct & other_correct))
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


def friedman_nemenyi(fold_scores: dict):
    from scipy.stats import friedmanchisquare
    import scikit_posthocs as sp
    log = get_logger()
    names = list(fold_scores.keys())
    matrix = np.array([fold_scores[n] for n in names])
    stat, p = friedmanchisquare(*matrix)
    log.info("  Friedman chi2=%.4f  p=%.5f  %s", stat, p,
             "(models differ)" if p < config.ALPHA else "(no significant difference)")

    mean_rank = pd.Series((-matrix).argsort(axis=0).argsort(axis=0).mean(axis=1) + 1,
                          index=names).sort_values()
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


# ═════════════════════════════════════════════════════════════════════════════
# 12. TRANSFORMER BASELINE   (was src/transformer_baseline.py)
# ═════════════════════════════════════════════════════════════════════════════
def train_distilbert(dataset):
    import torch
    from torch.utils.data import DataLoader, Dataset as TorchDataset
    log = get_logger()
    try:
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer)
    except Exception as exc:
        log.warning("Transformers unavailable (%s) — skipping DistilBERT.", exc)
        return None

    class _HeadlineDS(TorchDataset):
        def __init__(self, texts, labels, tokenizer, max_len):
            self.enc = tokenizer(list(texts), truncation=True, padding="max_length",
                                 max_length=max_len, return_tensors="pt")
            self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            return {"input_ids": self.enc["input_ids"][i],
                    "attention_mask": self.enc["attention_mask"][i],
                    "labels": self.labels[i]}

    def _class_weights(y):
        counts = np.bincount(y, minlength=len(config.CLASS_NAMES)).astype(float)
        w = counts.sum() / (len(counts) * np.clip(counts, 1, None))
        return torch.tensor(w, dtype=torch.float)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config.RANDOM_STATE)
    log.info("Fine-tuning %s on %s ...", config.TRANSFORMER_MODEL, device)
    if device == "cpu":
        log.warning("  No GPU detected — DistilBERT will be SLOW. In Colab set "
                    "Runtime->Change runtime type->GPU, or use --skip-transformer.")

    val_set = set(dataset.val_idx.tolist())
    tr_idx = np.array([i for i in dataset.train_idx if i not in val_set])
    df = dataset.df

    tok = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.TRANSFORMER_MODEL, num_labels=len(config.CLASS_NAMES),
        id2label=config.ID2LABEL, label2id=config.LABEL2ID).to(device)

    mk = lambda idx: _HeadlineDS(df.loc[idx, "title"], df.loc[idx, "target"],
                                 tok, config.TRANSFORMER_MAX_LEN)
    dl_tr = DataLoader(mk(tr_idx), batch_size=config.TRANSFORMER_BATCH, shuffle=True)
    dl_val = DataLoader(mk(dataset.val_idx), batch_size=32)
    dl_te = DataLoader(mk(dataset.test_idx), batch_size=32)

    opt = torch.optim.AdamW(model.parameters(), lr=config.TRANSFORMER_LR)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=_class_weights(df.loc[tr_idx, "target"].to_numpy()).to(device))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def evaluate(loader):
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for b in loader:
                ids = b["input_ids"].to(device)
                mask = b["attention_mask"].to(device)
                y = b["labels"].to(device)
                out = model(input_ids=ids, attention_mask=mask).logits
                tot += loss_fn(out, y).item() * len(y)
        return tot / len(loader.dataset)

    best_val, best_state, patience, bad = float("inf"), None, 2, 0
    for epoch in range(1, config.TRANSFORMER_EPOCHS + 1):
        model.train()
        for b in dl_tr:
            opt.zero_grad()
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            y = b["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        vloss = evaluate(dl_val)
        log.info("  epoch %d/%d  val_loss=%.4f", epoch, config.TRANSFORMER_EPOCHS, vloss)
        if vloss < best_val - 1e-4:
            best_val, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log.info("  early stopping (no val improvement).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    probs = []
    with torch.no_grad():
        for b in dl_te:
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            logit = model(input_ids=ids, attention_mask=mask).logits
            probs.append(torch.softmax(logit, dim=1).cpu().numpy())
    proba = np.vstack(probs)
    y_pred = proba.argmax(axis=1)
    log.info("  DistilBERT test predictions ready.")
    return y_pred, proba


# ═════════════════════════════════════════════════════════════════════════════
# 13. VISUALIZATION   (was src/visualization.py)
# ═════════════════════════════════════════════════════════════════════════════
sns.set_style("whitegrid")
_CLR = [config.PALETTE[c] for c in config.CLASS_NAMES]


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
        f"$\\kappa$={study['vader_vs_human_cohen_kappa']:.2f}", fontweight="bold")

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
                      "(overlap = lexicon cannot separate human labels)", fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    savefig("fig01_label_reliability_vader_vs_human.png")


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
    from wordcloud import STOPWORDS, WordCloud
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


def _grid(n):
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5.5 * nrows))
    return fig, np.atleast_1d(axes).flatten(), n


def plot_confusion_all(predictions: dict, y_test: np.ndarray) -> None:
    from sklearn.metrics import confusion_matrix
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
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize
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
        axes[idx].set_xlabel("FPR")
        axes[idx].set_ylabel("TPR")
        axes[idx].legend(fontsize=8, loc="lower right")
    for e in range(n, len(axes)):
        axes[e].set_visible(False)
    plt.suptitle("ROC curves (one-vs-rest)", fontsize=14, fontweight="bold", y=1.0)
    plt.tight_layout()
    savefig("fig10_roc_all.png")


def plot_pr_all(proba: dict, y_test: np.ndarray) -> None:
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from sklearn.preprocessing import label_binarize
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
        axes[idx].set_xlabel("Recall")
        axes[idx].set_ylabel("Precision")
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


# ═════════════════════════════════════════════════════════════════════════════
# 14. ORCHESTRATOR   (was run_pipeline.py)
# ═════════════════════════════════════════════════════════════════════════════
def run_view_ablation(bundle, y_train, y_test, resample_fn):
    """Isolate the contribution of each representation view (XGBoost + ADASYN)."""
    from xgboost import XGBClassifier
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
        Xtr_r, ytr_r = resample_fn(Xtr, y_train, "adasyn")
        clf = XGBClassifier(random_state=config.RANDOM_STATE, verbosity=0,
                            eval_metric="mlogloss")
        clf.fit(Xtr_r, ytr_r)
        f1 = macro_f1(y_test, clf.predict(Xte))
        rows.append({"Configuration": name, "Views": "+".join(views),
                     "N_features": Xtr.shape[1], "Macro_F1": round(f1, 4)})
        log.info("  %-28s macro-F1=%.4f", name, f1)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sentiment analysis pipeline (single-file).")
    p.add_argument("--fast", action="store_true", help="small budgets for a smoke test")
    p.add_argument("--skip-transformer", action="store_true", help="skip DistilBERT")
    # ignore Colab/Jupyter injected args (e.g. -f kernel.json)
    args, _ = p.parse_known_args()
    return args


def main(fast: bool | None = None, skip_transformer: bool | None = None) -> None:
    """Run the full study. Args override CLI flags when called in-notebook."""
    args = parse_args()
    fast = args.fast if fast is None else fast
    skip_transformer = args.skip_transformer if skip_transformer is None else skip_transformer

    # env-var overrides so `!FAST=1 python main.py` works too
    fast = fast or os.environ.get("SA_FAST") == "1"
    skip_transformer = skip_transformer or os.environ.get("SA_SKIP_TRANSFORMER") == "1"

    if fast:
        config.TUNING_ITER = 4
        config.BOOTSTRAP_ROUNDS = 300
        config.TRANSFORMER_EPOCHS = 1
        config.CV_FOLDS = 5

    log = setup_logging()
    if fast:
        log.info("FAST mode: reduced budgets (tuning=%d, bootstrap=%d, epochs=%d, cv=%d)",
                 config.TUNING_ITER, config.BOOTSTRAP_ROUNDS,
                 config.TRANSFORMER_EPOCHS, config.CV_FOLDS)
    ensure_nltk()

    # ── C1: human-annotated corpus ──────────────────────────────────────────
    section("STEP 1 — Load human-annotated corpus (C1)")
    ds = load_dataset()
    savecsv(ds.df[["title", "label", "target"]], "corpus_prepared.csv")

    # ── C2: VADER vs human reliability study ────────────────────────────────
    section("STEP 2 — Lexicon-vs-human label reliability (C2)")
    study = run_reliability_study(ds.df)
    plot_label_reliability(study)

    # ── C7: dataset representativeness ──────────────────────────────────────
    section("STEP 3 — Dataset representativeness & EDA (C7)")
    plot_dataset_overview(ds.df)
    plot_wordclouds(ds.df)
    dist_tbl = ds.df["label"].value_counts().reindex(config.CLASS_NAMES)
    savecsv(dist_tbl.rename_axis("Class").reset_index(name="Count"),
            "table1_class_distribution.csv")

    # ── C3: multi-view features ─────────────────────────────────────────────
    section("STEP 4 — Multi-view feature construction (C3)")
    bundle = build_feature_bundle(ds)
    plot_pca_variance(bundle)

    # ── balancing ───────────────────────────────────────────────────────────
    section("STEP 5 — Class balancing (ADASYN / SMOTE)")
    y_train, y_test = ds.y_train, ds.y_test
    dist = compare(bundle.X_train, y_train)
    plot_balancing(dist)
    X_train_res, y_train_res = resample(bundle.X_train, y_train, "adasyn")

    # ── ablation ────────────────────────────────────────────────────────────
    section("STEP 6 — View ablation study (C3 novelty evidence)")
    ablation_df = run_view_ablation(bundle, y_train, y_test, resample)
    savecsv(ablation_df, "table2_view_ablation.csv")
    plot_view_ablation(ablation_df)

    # ── classical models ────────────────────────────────────────────────────
    section("STEP 7 — Hyper-parameter tuning of classical models")
    best_models, best_params, fold_scores = tune_all(X_train_res, y_train_res)
    savejson(best_params, "best_hyperparameters.json")

    predictions = {}
    proba = {}
    for name, model in best_models.items():
        predictions[name] = model.predict(bundle.X_test)
        proba[name] = model.predict_proba(bundle.X_test)

    # ── C3: multi-view stacking ensemble ────────────────────────────────────
    section("STEP 8 — Multi-view late-fusion stacking ensemble (C3)")
    stack = fit_stacking(bundle, y_train)
    predictions["MultiViewStacking"] = stack.predict(bundle.X_test)
    proba["MultiViewStacking"] = stack.predict_proba(bundle.X_test)

    # ── C4: DistilBERT ──────────────────────────────────────────────────────
    if not skip_transformer:
        section("STEP 9 — DistilBERT transfer-learning baseline (C4)")
        out = train_distilbert(ds)
        if out is not None:
            predictions["DistilBERT"], proba["DistilBERT"] = out

    # ── C6: comprehensive evaluation ────────────────────────────────────────
    section("STEP 10 — Comprehensive evaluation (C6)")
    summary = summarise(predictions, y_test)
    log.info("\nModel summary (sorted by macro-F1):\n%s", summary.to_string(index=False))
    savecsv(summary, "table3_model_summary.csv")

    per_class = per_class_table(predictions, y_test)
    savecsv(per_class, "table4_per_class_metrics.csv")
    plot_per_class_f1(per_class)

    best_name = summary.iloc[0]["Model"]
    log.info("\nBest model: %s", best_name)
    log.info("\nClassification report (%s):\n%s", best_name,
             best_model_report(predictions, y_test, best_name))

    # ── C5: statistical significance ────────────────────────────────────────
    section("STEP 11 — Statistical significance testing (C5)")
    ci_df = bootstrap_ci(predictions, y_test)
    log.info("\nBootstrap 95%% CI on macro-F1:\n%s", ci_df.to_string(index=False))
    savecsv(ci_df, "table5_bootstrap_ci.csv")
    plot_model_ci(ci_df)

    mcnemar_df = mcnemar_vs_best(predictions, y_test, best_name)
    savecsv(mcnemar_df, "table6_mcnemar_vs_best.csv")

    omnibus, nemenyi = friedman_nemenyi(fold_scores)
    savejson(omnibus, "friedman_omnibus.json")
    savecsv(nemenyi.reset_index(names="Model"), "table7_nemenyi_pvalues.csv")
    plot_significance_matrix(nemenyi)

    # ── figures depending on all predictions ────────────────────────────────
    section("STEP 12 — Diagnostic figures")
    plot_confusion_all(predictions, y_test)
    plot_roc_all(proba, y_test)
    plot_pr_all(proba, y_test)

    # ── final ───────────────────────────────────────────────────────────────
    section("DONE — outputs written under ./outputs/")
    log.info("Best model: %s (macro-F1=%.4f, accuracy=%.4f)",
             best_name, summary.iloc[0]["Macro_F1"], summary.iloc[0]["Accuracy"])
    log.info("VADER-vs-human kappa was %.3f — motivating human supervision (C2).",
             study["vader_vs_human_cohen_kappa"])


if __name__ == "__main__":
    main()
