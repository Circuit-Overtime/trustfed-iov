"""Evaluation metrics that go beyond plain accuracy.

These functions are deliberately self-contained (they only need ``torch``,
``numpy`` and ``scikit-learn``) so they can be unit-tested in isolation and
reused by the benchmark scripts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F


def convergence_round(acc_curve: Sequence[float], target: float) -> int | None:
    """First (1-based) round at which accuracy reaches ``target``.

    Parameters
    ----------
    acc_curve:
        Test accuracy after every global round.
    target:
        Accuracy threshold in [0, 1].

    Returns
    -------
    int or None
        Round number (1-based) or ``None`` if the target is never reached.
    """
    for i, acc in enumerate(acc_curve):
        if acc >= target:
            return i + 1
    return None


@torch.no_grad()
def _predict(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32)
        out.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


@torch.no_grad()
def _per_sample_loss(model: nn.Module, X: np.ndarray, y: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32)
        yb = torch.as_tensor(y[i : i + batch_size], dtype=torch.long)
        out.append(F.cross_entropy(model(xb), yb, reduction="none").cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def attack_success_rate(
    model: nn.Module, X_test: np.ndarray, y_test: np.ndarray, attack_name: str, num_classes: int
) -> float:
    """Targeted poisoning success rate.

    For ``label_flip`` (``y -> C-1-y``) this is the fraction of test samples that
    the global model classifies as the *flipped* label, i.e. the attacker's goal.
    Untargeted attacks have no attacker label, so a per-model success rate is not
    defined (``nan``); their success is measured as the relative accuracy drop
    against a clean run (``1 - attack_resilience``).
    """
    if attack_name in (None, "", "none") or len(y_test) == 0:
        return 0.0
    pred = _predict(model, X_test)
    if attack_name == "label_flip":
        target = num_classes - 1 - np.asarray(y_test)
        # samples whose label is its own flip (odd C, middle class) cannot be attacked
        mask = target != np.asarray(y_test)
        if not mask.any():
            return 0.0
        return float(np.mean(pred[mask] == target[mask]))
    return float("nan")


def attack_resilience(acc_attacked: float, acc_clean: float) -> float:
    """Fraction of clean accuracy that survives the attack, clipped to [0, 1]."""
    if acc_clean <= 0:
        return 0.0
    return float(np.clip(acc_attacked / acc_clean, 0.0, 1.0))


def membership_inference_auc(
    model: nn.Module,
    X_members: np.ndarray,
    y_members: np.ndarray,
    X_non: np.ndarray,
    y_non: np.ndarray,
) -> float:
    """Loss-threshold membership-inference attack (Yeom et al., 2018).

    The attacker scores each sample by its negative loss; training members tend
    to have lower loss. Returns the ROC-AUC of that score, where 0.5 means no
    privacy leakage and 1.0 means perfect membership inference.
    """
    lm = _per_sample_loss(model, X_members, y_members)
    ln = _per_sample_loss(model, X_non, y_non)
    if len(lm) == 0 or len(ln) == 0:
        return 0.5
    scores = -np.concatenate([lm, ln])
    labels = np.concatenate([np.ones(len(lm)), np.zeros(len(ln))])
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=-1e9)
    return float(roc_auc_score(labels, scores))


def network_lifetime(alive_curve: Sequence[int], total: int, frac: float = 0.5) -> int | None:
    """First (1-based) round in which fewer than ``frac * total`` vehicles are alive.

    Returns ``None`` if the network stays above the threshold for the whole run.
    """
    thr = frac * total
    for i, alive in enumerate(alive_curve):
        if alive < thr:
            return i + 1
    return None


def detection_metrics(scores: np.ndarray, malicious: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision / recall / F1 of flagging vehicles whose trust is below ``threshold``.

    Parameters
    ----------
    scores:
        (V,) trust scores.
    malicious:
        (V,) boolean ground truth.
    """
    scores = np.asarray(scores, dtype=float)
    malicious = np.asarray(malicious, dtype=bool)
    flagged = scores < threshold
    tp = int(np.sum(flagged & malicious))
    fp = int(np.sum(flagged & ~malicious))
    fn = int(np.sum(~flagged & malicious))
    precision = tp / (tp + fp) if tp + fp else (1.0 if not malicious.any() else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def communication_overhead(upload_bytes: int, download_bytes: int, model_params: int, rounds: int) -> float:
    """Total traffic expressed in "dense model transfers" (32-bit) per round."""
    dense = 4 * max(model_params, 1) * max(rounds, 1)
    return float((upload_bytes + download_bytes) / dense)
