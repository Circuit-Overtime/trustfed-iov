"""Unit tests for the pure evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from trustfed.eval import metrics as M


class _Fixed(nn.Module):
    """Predicts class ``argmax(x[:, 0, :C])`` - lets tests control predictions."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.c = num_classes
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x[:, 0, : self.c] * 10 + self.dummy


def _onehot_inputs(labels, num_classes, T=3, F=6):
    X = np.zeros((len(labels), T, F), dtype=np.float32)
    X[np.arange(len(labels)), 0, labels] = 1.0
    return X


def test_convergence_round():
    assert M.convergence_round([0.1, 0.5, 0.81, 0.9], 0.8) == 3
    assert M.convergence_round([0.1, 0.2], 0.8) is None
    assert M.convergence_round([], 0.5) is None
    assert M.convergence_round([0.9], 0.9) == 1


def test_network_lifetime():
    assert M.network_lifetime([10, 9, 6, 4, 2], total=10, frac=0.5) == 4
    assert M.network_lifetime([10, 10, 10], total=10) is None
    assert M.network_lifetime([3], total=10, frac=0.5) == 1


def test_attack_resilience_bounds():
    assert M.attack_resilience(0.4, 0.8) == pytest.approx(0.5)
    assert M.attack_resilience(0.9, 0.8) == 1.0
    assert M.attack_resilience(0.5, 0.0) == 0.0


def test_attack_success_rate_label_flip():
    C = 4
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    flipped = C - 1 - y
    model = _Fixed(C)
    # model predicts the flipped label for every sample -> ASR 1
    assert M.attack_success_rate(model, _onehot_inputs(flipped, C), y, "label_flip", C) == pytest.approx(1.0)
    # model predicts the true label -> ASR 0
    assert M.attack_success_rate(model, _onehot_inputs(y, C), y, "label_flip", C) == pytest.approx(0.0)


def test_attack_success_rate_untargeted_and_none():
    C = 4
    y = np.array([0, 1, 2, 3])
    pred = np.array([0, 1, 0, 0])
    model = _Fixed(C)
    # untargeted attacks have no per-model success rate (measured against a clean run)
    assert np.isnan(M.attack_success_rate(model, _onehot_inputs(pred, C), y, "sign_flip", C))
    assert M.attack_success_rate(model, _onehot_inputs(pred, C), y, "none", C) == 0.0


def test_membership_inference_auc():
    C = 4
    rng = np.random.default_rng(0)
    y_mem = rng.integers(0, C, 200)
    y_non = rng.integers(0, C, 200)
    model = _Fixed(C)
    # members are classified confidently (low loss), non-members wrongly (high loss)
    X_mem = _onehot_inputs(y_mem, C)
    X_non = _onehot_inputs((y_non + 1) % C, C)
    auc = M.membership_inference_auc(model, X_mem, y_mem, X_non, y_non)
    assert auc == pytest.approx(1.0)
    # identical distributions -> no leakage
    auc_same = M.membership_inference_auc(model, X_mem, y_mem, X_mem.copy(), y_mem.copy())
    assert auc_same == pytest.approx(0.5)


def test_detection_metrics():
    scores = np.array([0.9, 0.8, 0.2, 0.1, 0.3])
    mal = np.array([False, False, True, True, False])
    d = M.detection_metrics(scores, mal, threshold=0.35)
    assert d["recall"] == pytest.approx(1.0)
    assert d["precision"] == pytest.approx(2 / 3)
    clean = M.detection_metrics(np.array([0.9, 0.8]), np.array([False, False]), 0.35)
    assert clean["precision"] == 1.0 and clean["recall"] == 1.0


def test_communication_overhead():
    # 10 rounds, 100 params, exactly one dense up + down per round -> 2.0
    assert M.communication_overhead(4000, 4000, 100, 10) == pytest.approx(2.0)
