"""Tests for trust, energy-aware selection, robust aggregation and attacks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from trustfed.config import SecurityConfig
from trustfed.security import (
    ClientSelector,
    TrustEvaluator,
    coordinate_median,
    eligible,
    energy_score,
    get_attack,
    krum,
    model_quality,
    participation_ratio,
    robust_aggregate,
    trimmed_mean,
    trust_weights,
)

GOOD = dict(forwarding=0.95, model_quality=0.9, reliability=0.95, mobility=0.8, participation=0.8)
BAD = dict(forwarding=0.3, model_quality=0.0, reliability=0.9, mobility=0.8, participation=0.8)


def _evaluator(n=4):
    return TrustEvaluator(n, SecurityConfig().trust_weights, ema=0.6, init=0.5)


# --------------------------------------------------------------------- trust
def test_trust_rises_for_good_and_falls_for_bad():
    te = _evaluator()
    for _ in range(10):
        te.update(0, **GOOD)
        te.update(1, **BAD)
    assert te.score(0) > 0.8
    assert te.score(1) < SecurityConfig().trust_threshold
    assert te.scores().shape == (4,)
    assert te.score(2) == pytest.approx(0.5)


def test_trust_asymmetric_drop_faster_than_rise():
    te = _evaluator()
    rise = te.update(0, **GOOD) - 0.5
    drop = 0.5 - te.update(
        1, forwarding=0.1, model_quality=0.1, reliability=0.1, mobility=0.1, participation=0.1
    )
    # raw distance from 0.5 is comparable, the drop must be larger
    assert drop > rise > 0


def test_single_bad_round_does_not_exclude_honest_vehicle():
    te = _evaluator()
    honest = dict(forwarding=0.9, reliability=0.9, mobility=0.7, participation=1.0)
    for _ in range(3):
        te.update(0, model_quality=1.0, **honest)
    before = te.score(0)
    te.update(0, model_quality=0.0, **honest)  # one atypical non-IID update
    assert te.score(0) > SecurityConfig().trust_threshold
    assert before - te.score(0) < 0.15


def test_participation_ratio_relative_to_expected_rate():
    from trustfed.security.trust import participation_ratio

    counts = np.array([3, 6, 0])
    np.testing.assert_allclose(participation_ratio(counts, 10, 0.3), [1.0, 1.0, 0.0])
    np.testing.assert_allclose(participation_ratio(counts, 10), [0.3, 0.6, 0.0])


def test_trust_quality_gate_and_penalise_and_factors():
    te = _evaluator()
    # perfect networking but adversarial updates cannot keep trust above threshold
    for _ in range(4):
        te.update(0, forwarding=1, model_quality=0.0, reliability=1, mobility=1, participation=1)
    assert te.score(0) < SecurityConfig().trust_threshold
    for _ in range(2):
        te.update(0, forwarding=1, model_quality=0.0, reliability=1, mobility=1, participation=1)
    assert te.score(0) < 0.1
    te.penalise(2, 0.2)
    assert te.score(2) == pytest.approx(0.3)
    te.penalise(2, 5.0)
    assert te.score(2) == 0.0
    f = te.factors(0)
    assert set(f) >= {"forwarding", "model_quality", "reliability", "mobility", "participation", "trust"}
    # None keeps the last observation
    te.update(3, forwarding=None, model_quality=0.9, reliability=None, mobility=None, participation=None)
    assert te.factors(3)["forwarding"] == pytest.approx(0.5)


def _honest_setup(seed=0, n=8, d=200):
    g = torch.Generator().manual_seed(seed)
    ref = torch.randn(d, generator=g)
    honest = ref + 0.6 * torch.randn(n, d, generator=g)
    return ref, honest, g


def test_model_quality_ranks_honest_above_attacks():
    ref, honest, g = _honest_setup()
    attacks = torch.stack(
        [-1.0 * honest[0], 10.0 * honest[1], torch.randn(200, generator=g), 1e-4 * honest[2]]
    )
    q = model_quality(torch.cat([honest, attacks]), ref)
    assert q.shape == (12,)
    assert np.all((q >= 0) & (q <= 1))
    assert q[:8].min() > 0.5
    assert q[8:].max() < 0.25
    assert q[8] == 0.0  # sign flip


def test_participation_ratio():
    np.testing.assert_allclose(participation_ratio([0, 5, 20], 10), [0, 0.5, 1.0])
    np.testing.assert_allclose(participation_ratio([1, 2], 0), [0.5, 0.5])


# -------------------------------------------------------------------- energy
def test_energy_score_range_and_monotone():
    e = energy_score([0.1, 0.9], [1.0, 3.0], [0.2, 0.9], [5.0, 40.0])
    assert e.shape == (2,)
    assert 0 <= e[0] < e[1] <= 1
    assert energy_score(1.0, 3.0, 1.0, 30.0)[0] == pytest.approx(1.0)
    assert energy_score(0.0, 0.0, 0.0, -10.0)[0] == pytest.approx(0.0)
    np.testing.assert_array_equal(eligible([0.1, 0.2, 0.15], 0.15), [False, True, True])


# ----------------------------------------------------------------- selection
@pytest.mark.parametrize("strategy", ["trust", "energy", "trust_energy"])
def test_selector_excludes_low_trust_and_respects_k(strategy):
    cfg = SecurityConfig(selection=strategy, trust_threshold=0.35)
    sel = ClientSelector(cfg, np.random.default_rng(0))
    cand = np.arange(10)
    trust = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.9, 0.6, 0.05, 0.5, 0.95])
    energy = np.linspace(0.1, 1.0, 10)
    stab = np.full(10, 0.5)
    for _ in range(20):
        s = sel.select(cand, 4, trust, energy, stab)
        assert len(s) == 4 and len(set(s.tolist())) == 4
        assert not set(s.tolist()) & {1, 3, 7}
    # more requested than eligible -> only the eligible ones
    s = sel.select(cand, 50, trust, energy, stab)
    assert set(s.tolist()) == {0, 2, 4, 5, 6, 8, 9}


def test_selector_random_deterministic_and_vid_indexed_arrays():
    cfg = SecurityConfig(selection="random")
    a = ClientSelector(cfg, np.random.default_rng(3)).select(np.arange(20), 5, None, None, None)
    b = ClientSelector(cfg, np.random.default_rng(3)).select(np.arange(20), 5, None, None, None)
    np.testing.assert_array_equal(a, b)
    assert len(ClientSelector(cfg, np.random.default_rng(0)).select(np.arange(3), 10, None, None, None)) == 3
    # full per-vehicle arrays indexed by vid
    cfg = SecurityConfig(selection="trust")
    trust = np.zeros(30)
    trust[[4, 17, 25]] = 0.9
    s = ClientSelector(cfg, np.random.default_rng(0)).select(
        np.array([4, 10, 17, 25]), 3, trust, np.ones(30), np.ones(30)
    )
    np.testing.assert_array_equal(s, [4, 17, 25])


def test_selector_prefers_high_score():
    cfg = SecurityConfig(selection="trust", trust_threshold=0.0)
    sel = ClientSelector(cfg, np.random.default_rng(1), epsilon=0.0, temperature=0.05)
    trust = np.linspace(0.0, 1.0, 20)
    counts = np.zeros(20)
    for _ in range(50):
        counts[sel.select(np.arange(20), 5, trust, trust, trust)] += 1
    assert counts[15:].sum() > 0.8 * counts.sum()


# --------------------------------------------------------------- aggregation
def test_trust_weights_formula():
    t, e, q = np.array([0.8, 0.6, 0.2]), np.array([0.5, 1.0, 1.0]), np.array([1.0, 0.0, 1.0])
    w = trust_weights(t, e, q, 0.5, 0.2, 0.3, threshold=0.35)
    raw = np.array([0.5 * 0.8 + 0.2 * 0.5 + 0.3, 0.5 * 0.6 + 0.2, 0.0])
    np.testing.assert_allclose(w, raw / raw.sum())
    w2 = trust_weights(t, e, q, 0.5, 0.2, 0.3, threshold=None)
    assert w2[2] > 0 and w2.sum() == pytest.approx(1.0)
    assert trust_weights([0.1], [1.0], [1.0], 0.5, 0.2, 0.3, threshold=0.35).sum() == 0


def _with_outlier(seed=0, n=9, d=50):
    g = torch.Generator().manual_seed(seed)
    true = torch.ones(d)
    deltas = true + 0.1 * torch.randn(n, d, generator=g)
    deltas[0] = 1e4 * torch.ones(d)
    return true, deltas


def test_robust_rules_resist_outlier():
    true, deltas = _with_outlier()
    assert (coordinate_median(deltas) - true).abs().max() < 0.2
    assert (trimmed_mean(deltas, 0.2) - true).abs().max() < 0.2
    agg, chosen = krum(deltas, num_byzantine=1, multi=1)
    assert 0 not in chosen and (agg - true).abs().max() < 0.5
    agg, chosen = krum(deltas, num_byzantine=1, multi=5)
    assert len(chosen) == 5 and 0 not in chosen
    assert (deltas.mean(0) - true).abs().max() > 100  # plain mean is destroyed


@pytest.mark.parametrize("method", ["fedavg", "median", "trimmed_mean", "krum", "trust_weighted"])
def test_robust_aggregate_dispatch(method):
    true, deltas = _with_outlier()
    cfg = SecurityConfig(trim_ratio=0.2)
    ns = np.full(9, 100)
    weights = np.full(9, 1 / 9) if method == "trust_weighted" else None
    agg, w = robust_aggregate(method, deltas, ns, weights, cfg)
    assert agg.shape == (50,)
    assert w.shape == (9,) and w.sum() == pytest.approx(1.0)
    if method == "fedavg":
        assert (agg - true).abs().max() > 100
    elif method == "trust_weighted":
        # clipping to the median norm bounds the outlier's influence
        assert (agg - true).abs().max() < 0.5
    else:
        assert (agg - true).abs().max() < 0.5
    if method == "krum":
        assert w[0] == 0


def test_trust_weighted_zero_weights_and_bad_method():
    _, deltas = _with_outlier()
    agg, w = robust_aggregate("trust_weighted", deltas, np.ones(9), np.zeros(9), SecurityConfig())
    assert float(agg.abs().sum()) == 0 and w.sum() == 0
    with pytest.raises(ValueError):
        robust_aggregate("bogus", deltas, np.ones(9), None, SecurityConfig())


# ------------------------------------------------------------------- attacks
def test_attacks_transform_as_specified():
    rng = np.random.default_rng(0)
    delta = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    X, y = np.zeros((5, 3, 2), np.float32), np.array([0, 1, 2, 3, 0])

    none = get_attack("none", 4, 5.0)
    assert torch.equal(none.poison_update(delta, rng), delta) and not none.is_free_rider

    lf = get_attack("label_flip", 4, 5.0)
    X2, y2 = lf.poison_data(X, y, rng)
    np.testing.assert_array_equal(y2, [3, 2, 1, 0, 3])
    assert X2 is X and y2.dtype == y.dtype

    assert torch.allclose(get_attack("sign_flip", 4, 5.0).poison_update(delta, rng), -5 * delta)
    assert torch.allclose(get_attack("scaling", 4, 5.0).poison_update(delta, rng), 5 * delta)

    gauss = get_attack("gaussian", 4, 5.0).poison_update(delta, rng)
    assert abs(float(gauss.std()) / (5 * float(delta.std())) - 1) < 0.1
    assert abs(float(torch.nn.functional.cosine_similarity(gauss, delta, dim=0))) < 0.15

    fr = get_attack("free_rider", 4, 5.0)
    assert fr.is_free_rider
    upd = fr.poison_update(torch.zeros(1000), rng)
    assert 0 < float(upd.norm()) < 1e-2
    assert fr.claimed_samples(100) > 100
    with pytest.raises(ValueError):
        get_attack("unknown", 4, 1.0)
