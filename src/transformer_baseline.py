from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset

from . import config
from .io_utils import get_logger


class _HeadlineDS(TorchDataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, padding="max_length",
                             max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(np.asarray(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "labels": self.labels[i],
        }


def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(config.CLASS_NAMES)).astype(float)
    w = counts.sum() / (len(counts) * np.clip(counts, 1, None))
    return torch.tensor(w, dtype=torch.float)


def train_distilbert(dataset) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Fine-tune DistilBERT. Returns (y_pred, y_proba) on the shared test split,
    aligned with dataset.test row order, or None if transformers is unavailable.
    """
    log = get_logger()
    try:
        from transformers import (AutoModelForSequenceClassification,
                                   AutoTokenizer)
    except Exception as exc:  # pragma: no cover
        log.warning("Transformers unavailable (%s) — skipping DistilBERT.", exc)
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config.RANDOM_STATE)
    log.info("Fine-tuning %s on %s ...", config.TRANSFORMER_MODEL, device)

    # train = full train minus the validation carve-out; val for early stopping
    val_set = set(dataset.val_idx.tolist())
    tr_idx = np.array([i for i in dataset.train_idx if i not in val_set])
    df = dataset.df

    tok = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.TRANSFORMER_MODEL,
        num_labels=len(config.CLASS_NAMES),
        id2label=config.ID2LABEL, label2id=config.LABEL2ID,
    ).to(device)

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

    def evaluate(loader) -> float:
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

    # predict on the shared test split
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
