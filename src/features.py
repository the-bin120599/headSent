
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from . import config
from .io_utils import get_logger


@dataclass
class ViewSpec:
    """Column span [start, end) of a view inside the fused feature matrix."""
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
    views: dict[str, ViewSpec]
    tfidf_vocab: np.ndarray
    pca: PCA
    n_pca: int
    pca_cumvar: np.ndarray

    def view_matrix(self, which: str, split: str = "train") -> np.ndarray:
        X = self.X_train if split == "train" else self.X_test
        return X[:, self.views[which].slice]

    def subset(self, view_names: list[str], split: str = "train") -> np.ndarray:
        """Concatenate a chosen subset of views (used by the ablation)."""
        return np.hstack([self.view_matrix(v, split) for v in view_names])


# ─────────────────────────────────────────────────────────────────────────────
# Individual view builders
# ─────────────────────────────────────────────────────────────────────────────
def _build_lexical(train_text, test_text):
    """TF-IDF -> PCA(95% variance) -> MinMax scaled."""
    log = get_logger()
    tfidf = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
    )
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
    """Sentence-transformer embeddings, MinMax scaled. Falls back gracefully."""
    log = get_logger()
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBEDDING_MODEL)
        tr = np.asarray(model.encode(list(train_raw), show_progress_bar=False,
                                     normalize_embeddings=True))
        te = np.asarray(model.encode(list(test_raw), show_progress_bar=False,
                                     normalize_embeddings=True))
        log.info("  Semantic: %s -> %d-d embeddings", config.EMBEDDING_MODEL, tr.shape[1])
    except Exception as exc:  # pragma: no cover - fallback path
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


_AFFECT_COLS = [
    "vader_neg", "vader_neu", "vader_pos", "vader_compound",
    "n_chars", "n_words", "avg_word_len", "upper_ratio",
    "n_exclaim", "n_question", "n_digits",
]


def _affective_row(raw: str, sia) -> list[float]:
    s = sia.polarity_scores(raw)
    words = raw.split()
    n_chars = max(len(raw), 1)
    n_words = max(len(words), 1)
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
    sia = SentimentIntensityAnalyzer()
    tr = np.array([_affective_row(t, sia) for t in train_raw], dtype=float)
    te = np.array([_affective_row(t, sia) for t in test_raw], dtype=float)
    scaler = MinMaxScaler().fit(tr)
    get_logger().info("  Affective: %d hand-crafted signals", tr.shape[1])
    return scaler.transform(tr), scaler.transform(te)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def build_feature_bundle(dataset) -> FeatureBundle:
    """Fit all three views on train, transform test, and stack into one matrix."""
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
             X_train.shape, X_test.shape,
             lex_tr.shape[1], sem_tr.shape[1], aff_tr.shape[1])

    return FeatureBundle(X_train, X_test, views, vocab, pca, n_pca, pca_cumvar)
