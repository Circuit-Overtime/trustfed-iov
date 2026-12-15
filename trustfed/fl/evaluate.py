"""Evaluation helpers for the global model."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn


def _batches(X: np.ndarray, batch_size: int):
    for start in range(0, len(X), batch_size):
        yield torch.as_tensor(X[start : start + batch_size], dtype=torch.float32)


def _device(model: nn.Module) -> torch.device:
    p = next(model.parameters(), None)
    return p.device if p is not None else torch.device("cpu")


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> torch.Tensor:
    """Logits of ``model`` on ``X`` (eval mode, no gradients), on CPU."""
    model.eval()
    dev = _device(model)
    outs = [model(xb.to(dev)).cpu() for xb in _batches(X, batch_size)]
    return torch.cat(outs) if outs else torch.zeros(0)


def predict(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Predicted class labels ``(N,)``."""
    if len(X) == 0:
        return np.zeros(0, dtype=np.int64)
    return predict_logits(model, X, batch_size).argmax(1).numpy()


def per_sample_loss(model: nn.Module, X: np.ndarray, y: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Cross-entropy of every sample (used by the membership-inference metric)."""
    if len(X) == 0:
        return np.zeros(0, dtype=np.float32)
    logits = predict_logits(model, X, batch_size)
    target = torch.as_tensor(np.asarray(y), dtype=torch.long)
    return nn.functional.cross_entropy(logits, target, reduction="none").numpy()


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, num_classes: int, batch_size: int = 512) -> dict:
    """Accuracy, macro precision / recall / F1, mean loss and confusion matrix."""
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "loss": 0.0,
            "confusion": [[0] * num_classes for _ in range(num_classes)],
        }
    logits = predict_logits(model, X, batch_size)
    loss = float(nn.functional.cross_entropy(logits, torch.as_tensor(y)).item())
    pred = logits.argmax(1).numpy()
    labels = list(range(num_classes))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float((pred == y).mean()),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "loss": loss if np.isfinite(loss) else float("inf"),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }
