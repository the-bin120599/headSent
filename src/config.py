from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE: int = 42

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH: str = "sentiment_datasetv374 - v374_annotation.csv"
TEXT_COL: str = "title"
LABEL_COL: str = "sentiment"

# Canonical 3-class label space. Order defines the integer encoding used
# everywhere (Negative=0, Neutral=1, Positive=2).
CLASS_NAMES: list[str] = ["Negative", "Neutral", "Positive"]
LABEL2ID: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
ID2LABEL: dict[int, str] = {i: c for c, i in LABEL2ID.items()}

TEST_SIZE: float = 0.30          # held-out test proportion (stratified)
VAL_SIZE: float = 0.15           # validation carved from TRAIN (transformer early stop)

# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
TFIDF_MAX_FEATURES: int = 2000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
PCA_VARIANCE_TARGET: float = 0.95
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"  # 384-d semantic view

# ─────────────────────────────────────────────────────────────────────────────
# Cross-validation & tuning
# ─────────────────────────────────────────────────────────────────────────────
CV_FOLDS: int = 10
TUNING_ITER: int = 25            # RandomizedSearchCV budget per model

# ─────────────────────────────────────────────────────────────────────────────
# Statistical testing
# ─────────────────────────────────────────────────────────────────────────────
BOOTSTRAP_ROUNDS: int = 2000
ALPHA: float = 0.05

# ─────────────────────────────────────────────────────────────────────────────
# Transformer baseline (DistilBERT fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────
TRANSFORMER_MODEL: str = "distilbert-base-uncased"
TRANSFORMER_EPOCHS: int = 6
TRANSFORMER_BATCH: int = 16
TRANSFORMER_LR: float = 2e-5
TRANSFORMER_MAX_LEN: int = 64    # headlines are short (median 8 words)


# ─────────────────────────────────────────────────────────────────────────────
# Output layout
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Paths:
    base: Path = Path("outputs")
    logs: Path = field(init=False)
    csv: Path = field(init=False)
    images: Path = field(init=False)
    models: Path = field(init=False)
    checkpoints: Path = field(init=False)

    def __post_init__(self) -> None:
        self.logs = self.base / "logs"
        self.csv = self.base / "csv"
        self.images = self.base / "images"
        self.models = self.base / "models"
        self.checkpoints = self.base / "checkpoints"

    def make(self) -> "Paths":
        for d in (self.logs, self.csv, self.images, self.models, self.checkpoints):
            d.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths().make()

# Consistent colour palette used across every figure.
PALETTE: dict[str, str] = {
    "Negative": "#3498db",
    "Neutral": "#2ecc71",
    "Positive": "#e74c3c",
}
