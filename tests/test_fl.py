"""Tests for local training, server aggregation rules and evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from trustfed.config import DataConfig, FLConfig
from trustfed.data import make_iov_dataset, partition
from trustfed.fl import LocalTrainer, evaluate, get_algorithm, per_sample_loss, predict
from trustfed.fl.client import effective_steps
from trustfed.models import build_model
from trustfed.types import ClientUpdate
from trustfed.utils import get_flat_params, set_flat_params

ALGOS = ["fedavg", "fedprox", "fednova", "feddyn", "scaffold"]


@pytest.fixture(scope="module")
def fed_data():
    Xtr, ytr, Xte, yte = make_iov_dataset(DataConfig(num_samples=4000), seed=0)
    parts = partition(ytr, 5, "dirichlet", 0.5, np.random.default_rng(0))
    return Xtr, ytr, Xte, yte, parts


@pytest.mark.parametrize("algo", ALGOS)
def test_algorithm_improves(fed_data, algo):
    Xtr, ytr, Xte, yte, parts = fed_data
    cfg = FLConfig(algorithm=algo, model="mlp", local_epochs=3, lr=0.05)
    model = build_model("mlp", 8, 12, 4, seed=0)
    g = get_flat_params(model)
    acc0 = evaluate(model, Xte, yte, 4)["accuracy"]
    server = get_algorithm(algo, cfg, g.numel(), num_clients=5)
    trainer = LocalTrainer(cfg)
    states = [{} for _ in parts]
    rng = np.random.default_rng(0)
    for _ in range(3):
        updates = []
        for i, idx in enumerate(parts):
            u = trainer.train(model, g, Xtr[idx], ytr[idx], states[i], server.state, rng)
            assert u.vid == -1 and u.num_samples == len(idx) and u.delta.shape == g.shape
            assert u.num_steps == 3 * int(np.ceil(len(idx) / 32))
            updates.append(u)
        g = server.aggregate(g, updates)
        assert torch.isfinite(g).all()
        set_flat_params(model, g)
    acc = evaluate(model, Xte, yte, 4)["accuracy"]
    assert acc > acc0 + 0.2 and acc > 0.6
    if algo == "scaffold":
        assert "c_delta" in updates[0].extra and server.state["c"].abs().sum() > 0
        assert "c" in states[0]
    if algo == "feddyn":
        assert "h" in states[0] and server.state["h"].abs().sum() > 0


def test_fedavg_weights_override():
    cfg = FLConfig()
    server = get_algorithm("fedavg", cfg, 3)
    g = torch.zeros(3)
    ups = [
        ClientUpdate(0, torch.tensor([1.0, 0.0, 0.0]), 100, 0.0, 1),
        ClientUpdate(1, torch.tensor([0.0, 1.0, 0.0]), 300, 0.0, 1),
    ]
    torch.testing.assert_close(server.aggregate(g, ups), torch.tensor([0.25, 0.75, 0.0]))
    torch.testing.assert_close(
        server.aggregate(g, ups, np.array([3.0, 1.0])), torch.tensor([0.75, 0.25, 0.0])
    )
    torch.testing.assert_close(server.aggregate(g, ups, np.array([1.0, 0.0])), torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(server.aggregate(g, []), g)


def test_fednova_normalisation():
    cfg = FLConfig()
    server = get_algorithm("fednova", cfg, 1)
    # client 0: 1 step of size 1; client 1: 4 steps of total size 4 -> both have per-step 1
    ups = [ClientUpdate(0, torch.tensor([1.0]), 1, 0.0, 1), ClientUpdate(1, torch.tensor([4.0]), 1, 0.0, 4)]
    out = server.aggregate(torch.zeros(1), ups)
    # tau_eff = 2.5, normalised direction = 1 -> 2.5 (FedAvg would also give 2.5 here)
    torch.testing.assert_close(out, torch.tensor([2.5]))
    ups[1] = ClientUpdate(1, torch.tensor([-4.0]), 3, 0.0, 4)
    out = server.aggregate(torch.zeros(1), ups)  # p = (0.25, 0.75), tau_eff = 3.25
    torch.testing.assert_close(out, torch.tensor([3.25 * (0.25 - 0.75)]))
    assert effective_steps(5, 0.0) == 5.0 and effective_steps(5, 0.9) < 5 / 0.1


def test_fedprox_stays_closer_to_global(fed_data):
    Xtr, ytr, *_, parts = fed_data
    idx = parts[0]
    norms = {}
    for mu in (0.0, 1.0):
        cfg = FLConfig(algorithm="fedprox", prox_mu=mu, local_epochs=2)
        model = build_model("mlp", 8, 12, 4, seed=0)
        g = get_flat_params(model)
        u = LocalTrainer(cfg).train(model, g, Xtr[idx], ytr[idx], {}, {}, np.random.default_rng(0))
        norms[mu] = float(u.delta.norm())
    assert norms[1.0] < norms[0.0]


def test_other_models_train(fed_data):
    Xtr, ytr, Xte, yte, parts = fed_data
    cfg = FLConfig(local_epochs=1)
    for name in ("cnn", "lstm", "transformer"):
        model = build_model(name, 8, 12, 4, seed=0)
        g = get_flat_params(model)
        u = LocalTrainer(cfg).train(model, g, Xtr[:256], ytr[:256], {}, {}, np.random.default_rng(0))
        assert torch.isfinite(u.delta).all() and u.delta.abs().sum() > 0 and np.isfinite(u.train_loss)


def test_empty_client_and_eval_helpers(fed_data):
    Xtr, ytr, Xte, yte, _ = fed_data
    model = build_model("mlp", 8, 12, 4, seed=0)
    g = get_flat_params(model)
    u = LocalTrainer(FLConfig(algorithm="scaffold")).train(
        model, g, Xtr[:0], ytr[:0], {}, {}, np.random.default_rng(0)
    )
    assert u.num_samples == 0 and u.delta.abs().sum() == 0 and "c_delta" in u.extra
    assert predict(model, Xte).shape == yte.shape
    losses = per_sample_loss(model, Xte, yte)
    assert losses.shape == yte.shape and (losses >= 0).all()
    res = evaluate(model, Xte, yte, 4)
    assert set(res) == {"accuracy", "precision", "recall", "f1", "loss", "confusion"}
    with pytest.raises(ValueError):
        get_algorithm("fedsgd?", FLConfig(), 3)
