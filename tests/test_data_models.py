"""Tests for the synthetic IoV dataset, partitioning and models."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from trustfed.config import DataConfig
from trustfed.data import (
    CLASS_NAMES,
    FEATURE_NAMES,
    data_quality,
    label_entropy,
    make_iov_dataset,
    partition,
)
from trustfed.fl.evaluate import evaluate
from trustfed.models import build_model
from trustfed.utils import num_params

CFG = DataConfig(num_samples=2000, seq_len=12)


@pytest.fixture(scope="module")
def data():
    return make_iov_dataset(CFG, seed=0)


def test_dataset_shapes_and_dtypes(data):
    Xtr, ytr, Xte, yte = data
    assert Xtr.shape == (1600, 12, len(FEATURE_NAMES)) and Xte.shape == (400, 12, 8)
    assert Xtr.dtype == np.float32 and ytr.dtype == np.int64
    assert len(FEATURE_NAMES) == 8 and len(CLASS_NAMES) == 4
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all()
    # standardised with train statistics
    np.testing.assert_allclose(Xtr.mean(axis=(0, 1)), 0.0, atol=1e-3)
    np.testing.assert_allclose(Xtr.std(axis=(0, 1)), 1.0, atol=1e-2)


def test_dataset_deterministic(data):
    again = make_iov_dataset(CFG, seed=0)
    for a, b in zip(data, again):
        np.testing.assert_array_equal(a, b)
    other = make_iov_dataset(CFG, seed=1)
    assert not np.array_equal(data[0], other[0])


def test_class_balance(data):
    _, ytr, _, yte = data
    for y in (ytr, yte):
        counts = np.bincount(y, minlength=4)
        assert counts.min() >= 0.9 * counts.max()


def test_partition_iid_covers_all():
    y = np.random.default_rng(0).integers(0, 4, 1000)
    parts = partition(y, 10, "iid", 0.5, np.random.default_rng(0))
    allidx = np.concatenate(parts)
    assert len(allidx) == 1000 and len(np.unique(allidx)) == 1000
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1


def test_partition_dirichlet_skew_and_min_size():
    y = np.repeat(np.arange(4), 500)
    parts = partition(y, 20, "dirichlet", 0.1, np.random.default_rng(0), min_size=10)
    allidx = np.concatenate(parts)
    assert len(allidx) == 2000 and len(np.unique(allidx)) == 2000
    assert min(len(p) for p in parts) >= 10
    ent_skew = np.mean([label_entropy(y[p], 4) for p in parts])
    iid = partition(y, 20, "iid", 0.1, np.random.default_rng(0))
    ent_iid = np.mean([label_entropy(y[p], 4) for p in iid])
    assert ent_skew < 0.7 < ent_iid
    with pytest.raises(ValueError):
        partition(y, 4, "nope", 0.5, np.random.default_rng(0))


def test_entropy_and_quality():
    assert label_entropy(np.array([0, 1, 2, 3]), 4) == pytest.approx(1.0)
    assert label_entropy(np.zeros(10, dtype=int), 4) == 0.0
    q_good = data_quality(np.arange(400) % 4, 4, 400)
    q_bad = data_quality(np.zeros(40, dtype=int), 4, 400)
    assert q_good == pytest.approx(1.0) and 0.0 <= q_bad < 0.1


@pytest.mark.parametrize("name", ["mlp", "cnn", "lstm", "transformer"])
def test_model_forward(name):
    model = build_model(name, 8, 12, 4, seed=0)
    out = model(torch.randn(5, 12, 8))
    assert out.shape == (5, 4)
    assert num_params(model) < 50_000
    again = build_model(name, 8, 12, 4, seed=0)
    for p, q in zip(model.parameters(), again.parameters()):
        assert torch.equal(p, q)


def test_centralised_training_learns():
    Xtr, ytr, Xte, yte = make_iov_dataset(DataConfig(num_samples=6000), seed=3)
    torch.manual_seed(0)
    model = build_model("mlp", 8, 12, 4, seed=0)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    rng = np.random.default_rng(0)
    for _ in range(4):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 32):
            b = perm[i : i + 32]
            opt.zero_grad()
            nn.functional.cross_entropy(model(X[b]), y[b]).backward()
            opt.step()
    res = evaluate(model, Xte, yte, 4)
    assert res["accuracy"] > 0.75
    assert 0 < res["f1"] <= 1 and len(res["confusion"]) == 4
    assert sum(map(sum, res["confusion"])) == len(yte)


def test_xgboost_baselines(data):
    pytest.importorskip("xgboost")
    from trustfed.models import XGBoostBaseline, federated_xgb_bagging

    Xtr, ytr, Xte, yte = data
    model = XGBoostBaseline(num_classes=4, n_estimators=40).fit(Xtr, ytr)
    proba = model.predict_proba(Xte)
    assert proba.shape == (len(Xte), 4)
    np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-5)
    assert (model.predict(Xte) == yte).mean() > 0.6
    parts = partition(ytr, 4, "dirichlet", 0.3, np.random.default_rng(0))
    client_data = [(Xtr[p], ytr[p]) for p in parts] + [(Xtr[:5], np.zeros(5, dtype=np.int64))]
    pred = federated_xgb_bagging(client_data, Xte, num_classes=4, n_estimators=30)
    assert pred.shape == (len(Xte),) and (pred == yte).mean() > 0.4
