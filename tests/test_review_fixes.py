"""Regression tests for correctness fixes found in the technical review."""

import numpy as np
import pytest
import torch

from trustfed.config import CompressionConfig, Config, FLConfig
from trustfed.core.hierarchy import MIN_SECURE_GROUP, Contribution, EdgeServer, RSUNode
from trustfed.fl.algorithms import get_algorithm
from trustfed.security.compression import Compressor
from trustfed.types import ClientUpdate


def _updates(n=6, dim=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    ups = []
    for i in range(n):
        a = float(1 + 3 * i)
        ups.append(
            ClientUpdate(
                i,
                torch.randn(dim, generator=g),
                num_samples=10 + 5 * i,
                train_loss=0.0,
                num_steps=int(a),
                extra={"a": a},
            )
        )
    return ups


def test_hierarchical_fednova_equals_flat_fednova():
    cfg = Config().override({"fl.algorithm": "fednova"})
    ups = _updates()
    dim = ups[0].delta.numel()
    g0 = torch.zeros(dim)
    flat = get_algorithm("fednova", cfg.fl, dim).aggregate(g0, ups)

    edge = EdgeServer(0, cfg, trust=None, rsus={})
    supers = []
    for part in (ups[:3], ups[3:]):
        n = np.array([u.num_samples for u in part], dtype=float)
        w = n / n.sum()
        contribs = [Contribution(u.vid, 0, u, 0.5, 0.5, 1.0) for u in part]
        d = edge._combine(torch.stack([u.delta for u in part]), w, contribs)
        a_e = float((w * np.array([u.extra["a"] for u in part])).sum())
        supers.append(ClientUpdate(-1, d, int(n.sum()), 0.0, int(round(a_e)), extra={"a": a_e}))
    hier = get_algorithm("fednova", cfg.fl, dim).aggregate(g0, supers)
    torch.testing.assert_close(hier, flat, rtol=1e-5, atol=1e-6)


def test_feddyn_server_state_ignores_rejected_updates_and_uses_delta_sum():
    fl = FLConfig(algorithm="feddyn", dyn_alpha=0.1)
    ups = _updates(n=4)
    dim = ups[0].delta.numel()
    alg = get_algorithm("feddyn", fl, dim, num_clients=10)
    w = np.array([0.5, 0.5, 0.0, 0.0])  # last two rejected by the trust model
    alg.aggregate(torch.zeros(dim), ups, w)
    expected = -0.1 / 10 * (ups[0].delta + ups[1].delta)
    torch.testing.assert_close(alg.state["h"], expected)
    # an aggregation point reporting delta_sum is treated as the sum of its clients
    alg2 = get_algorithm("feddyn", fl, dim, num_clients=10)
    sup = ClientUpdate(-1, ups[0].delta, 20, 0.0, 1, extra={"delta_sum": ups[0].delta * 3})
    alg2.aggregate(torch.zeros(dim), [sup])
    torch.testing.assert_close(alg2.state["h"], -0.1 / 10 * ups[0].delta * 3)


def test_error_feedback_rollback_keeps_mass_of_undelivered_update():
    comp = Compressor(CompressionConfig(method="topk", topk_ratio=0.2, error_feedback=True))
    d = torch.arange(1.0, 11.0)
    comp.compress(0, d)
    comp.undelivered(0)  # upload failed: nothing reached the server
    torch.testing.assert_close(comp.residual[0], d)
    payload, _ = comp.compress(0, torch.zeros(10))
    torch.testing.assert_close(comp.decompress(payload) + comp.residual[0], d)


def test_secure_sum_requires_minimum_group_size():
    rsu = RSUNode(0, 0)
    from trustfed.types import TxResult

    def ok(vid, nbytes):
        return TxResult(True, 0.01, 0.0, 1, 1, nbytes)

    vecs = {v: torch.ones(4) * v for v in range(MIN_SECURE_GROUP - 1)}
    total, survivors, _, _ = rsu.secure_sum(list(vecs), vecs, ok, 0.5, seed=1)
    assert total is None and survivors == []
    vecs = {v: torch.ones(4) * v for v in range(MIN_SECURE_GROUP)}
    total, survivors, _, failed = rsu.secure_sum(list(vecs), vecs, ok, 0.5, seed=1)
    assert sorted(survivors) == list(range(MIN_SECURE_GROUP)) and failed == []
    torch.testing.assert_close(total, torch.ones(4) * sum(range(MIN_SECURE_GROUP)), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("secure", [False, True])
def test_secure_groups_never_release_fewer_than_three_vehicles(secure, monkeypatch):
    from trustfed.core import hierarchy
    from trustfed.core.runner import Experiment

    sizes = []
    orig = hierarchy.RSUNode.secure_sum

    def spy(self, vids, vectors, uplink, threshold_frac, seed):
        out = orig(self, vids, vectors, uplink, threshold_frac, seed)
        if out[0] is not None:
            sizes.append(len(out[1]))
        return out

    monkeypatch.setattr(hierarchy.RSUNode, "secure_sum", spy)
    cfg = Config.load("configs/smoke.yaml").override({"privacy.secure_agg": secure, "fl.rounds": 3})
    Experiment(cfg).run()
    if secure:
        assert sizes and min(sizes) >= MIN_SECURE_GROUP
    else:
        assert sizes == []


def test_client_state_committed_only_for_accepted_updates():
    from trustfed.core.runner import Experiment

    cfg = Config.load("configs/smoke.yaml").override(
        {
            "fl.algorithm": "scaffold",
            "fl.rounds": 2,
            "security.attack": "sign_flip",
            "security.malicious_frac": 0.3,
        }
    )
    exp = Experiment(cfg)
    hist = exp.run()
    assert hist.rounds
    # every committed SCAFFOLD state belongs to a vehicle that was selected at some point
    for vid, st in enumerate(exp.client_state):
        if "c" in st:
            assert exp.selected_counts[vid] > 0
    assert not exp._pending_state


def test_dp_accountant_counts_edge_rounds():
    from trustfed.core.runner import Experiment

    base = Config.load("configs/smoke.yaml").override(
        {"privacy.dp": True, "privacy.dp_noise": 1.0, "fl.rounds": 2}
    )
    eps1 = Experiment(base).run().summary["final_epsilon"]
    eps2 = Experiment(base.override({"fl.edge_rounds": 2})).run().summary["final_epsilon"]
    assert eps2 > eps1 > 0
