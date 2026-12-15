"""Tests for differential privacy, Shamir sharing, secure aggregation and compression."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from trustfed.config import CompressionConfig
from trustfed.security import (
    AdaptiveFrequency,
    Compressor,
    RDPAccountant,
    SecureAggregator,
    clip_and_noise,
    shamir_reconstruct,
    shamir_split,
)


# ------------------------------------------------------------------------ DP
def test_clip_without_noise():
    d = torch.full((100,), 1.0)  # norm 10
    out = clip_and_noise(d, clip=1.0, noise_multiplier=0.0)
    assert float(out.norm()) == pytest.approx(1.0, rel=1e-5)
    small = torch.full((100,), 0.01)  # norm 0.1 untouched
    assert torch.allclose(clip_and_noise(small, 1.0, 0.0), small)


def test_dp_noise_std_matches():
    g = torch.Generator().manual_seed(0)
    out = clip_and_noise(torch.zeros(200_000), clip=2.0, noise_multiplier=0.5, generator=g)
    assert float(out.std()) == pytest.approx(1.0, rel=0.02)  # sigma * C
    assert abs(float(out.mean())) < 0.01
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.equal(clip_and_noise(torch.ones(10), 1, 1, g1), clip_and_noise(torch.ones(10), 1, 1, g2))


def test_accountant_monotonicity():
    acc = RDPAccountant(noise_multiplier=1.0, sample_rate=0.1)
    assert acc.epsilon(1e-5) == 0.0
    acc.step(10)
    e10 = acc.epsilon(1e-5)
    acc.step(90)
    e100 = acc.epsilon(1e-5)
    assert 0 < e10 < e100 < np.inf
    noisier = RDPAccountant(noise_multiplier=2.0, sample_rate=0.1)
    noisier.step(100)
    assert noisier.epsilon(1e-5) < e100
    less_sampled = RDPAccountant(noise_multiplier=1.0, sample_rate=0.01)
    less_sampled.step(100)
    assert less_sampled.epsilon(1e-5) < e100


def test_accountant_full_batch_matches_gaussian_rdp():
    # q = 1: RDP of the Gaussian mechanism is alpha / (2 sigma^2); check one point by hand
    acc = RDPAccountant(noise_multiplier=4.0, sample_rate=1.0, orders=[8])
    acc.step(1)
    a, delta = 8.0, 1e-5
    expected = a / 32 + np.log1p(-1 / a) - (np.log(delta) + np.log(a)) / (a - 1)
    assert acc.epsilon(delta) == pytest.approx(expected)


# -------------------------------------------------------------------- Shamir
def test_shamir_roundtrip_t_of_n():
    secret = 123456789012345678
    shares = shamir_split(secret, n=7, t=4, rng=np.random.default_rng(0))
    assert len(shares) == 7
    r = random.Random(0)
    for _ in range(10):
        assert shamir_reconstruct(r.sample(shares, 4)) == secret
    assert shamir_reconstruct(shares) == secret
    assert shamir_reconstruct(shares[:3]) != secret  # below threshold reveals nothing useful
    assert shamir_reconstruct(shamir_split(42, 3, 3)[::-1]) == 42  # secrets-based rng
    with pytest.raises(ValueError):
        shamir_split(1, 3, 4)


# --------------------------------------------------------- secure aggregation
def _vectors(ids, dim=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {i: 0.01 * torch.randn(dim, generator=g) for i in ids}


def test_secure_aggregation_sum_without_dropouts():
    ids = [3, 7, 11, 20, 42]
    vecs = _vectors(ids)
    sa = SecureAggregator(ids, dim=300, threshold=3, seed=1)
    masked = {i: sa.mask(i, v) for i, v in vecs.items()}
    for i in ids:  # individual masked vectors look nothing like the true ones
        assert float((masked[i] - vecs[i]).norm()) > 100 * float(vecs[i].norm())
    true = sum(vecs.values())
    got = sa.unmask_sum(masked, dropped=[])
    assert float((got - true).norm() / true.norm()) < 1e-3
    assert got.dtype == torch.float32


def test_secure_aggregation_with_dropouts():
    ids = list(range(6))
    vecs = _vectors(ids, seed=2)
    sa = SecureAggregator(ids, dim=300, threshold=0.6, seed=5)  # fraction -> 4 of 6
    assert sa.threshold == 4
    masked = {i: sa.mask(i, v) for i, v in vecs.items()}
    # client 2 dropped after masking (vector never arrives), client 4 declared dropped
    received = {i: m for i, m in masked.items() if i != 2}
    got = sa.unmask_sum(received, dropped=[4])
    true = sum(vecs[i] for i in ids if i not in (2, 4))
    assert float((got - true).norm() / true.norm()) < 1e-3
    # naive sum of survivors is wrong because of dangling masks
    naive = sum(received[i] for i in received if i != 4)
    assert float((naive - true).norm()) > 10 * float(true.norm())
    with pytest.raises(RuntimeError):
        sa.unmask_sum({i: masked[i] for i in (0, 1, 3)}, dropped=[])


# --------------------------------------------------------------- compression
def _delta(d=1000, seed=0):
    return torch.randn(d, generator=torch.Generator().manual_seed(seed))


def test_compression_none_is_lossless():
    c = Compressor(CompressionConfig(method="none"))
    d = _delta()
    payload, nbytes = c.compress(0, d)
    assert nbytes == 4000 and torch.equal(c.decompress(payload), d)


@pytest.mark.parametrize(
    "method,expected",
    [("topk", 100 * 8), ("quant", 1000 + 4), ("topk_quant", 100 * 4 + 100 + 4)],
)
def test_compression_byte_savings(method, expected):
    c = Compressor(CompressionConfig(method=method, topk_ratio=0.1, quant_bits=8))
    payload, nbytes = c.compress(0, _delta())
    assert nbytes == expected < 4000
    out = c.decompress(payload)
    assert out.shape == (1000,) and out.dtype == torch.float32
    if "topk" in method:
        assert int((out != 0).sum()) <= 100


@pytest.mark.parametrize("method", ["topk", "quant", "topk_quant"])
def test_error_feedback_recovers_dense_sum(method):
    cfg = CompressionConfig(method=method, topk_ratio=0.05, quant_bits=4, error_feedback=True)
    c = Compressor(cfg, seed=0)
    dense_sum, sent_sum = torch.zeros(500), torch.zeros(500)
    rounds = 100
    for t in range(rounds):
        d = _delta(500, seed=t) * 0.1 + 0.05
        dense_sum += d
        payload, _ = c.compress(7, d)
        sent_sum += c.decompress(payload)
    # sent + residual == dense exactly; the residual stays bounded so the relative error vanishes
    assert torch.allclose(sent_sum + c.residual[7], dense_sum, atol=1e-3)
    assert float((sent_sum - dense_sum).norm() / dense_sum.norm()) < 0.1
    # without error feedback top-k loses most of the mass
    if method == "topk":
        c2 = Compressor(CompressionConfig(method="topk", topk_ratio=0.05, error_feedback=False))
        no_ef = sum(c2.decompress(c2.compress(7, _delta(500, seed=t) * 0.1 + 0.05)[0]) for t in range(rounds))
        assert float((no_ef - dense_sum).norm() / dense_sum.norm()) > 0.5


def test_quantisation_unbiased():
    cfg = CompressionConfig(method="quant", quant_bits=3, error_feedback=False)
    c = Compressor(cfg, seed=0)
    d = _delta(200, seed=3)
    mean = torch.zeros(200)
    trials = 500
    for _ in range(trials):
        mean += c.decompress(c.compress(0, d)[0]) / trials
    assert float((mean - d).abs().max()) < 0.1 * float(d.abs().max())
    # a single quantised copy is noticeably noisier than the average
    single = c.decompress(c.compress(0, d)[0])
    assert float((single - d).norm()) > 3 * float((mean - d).norm())


def test_adaptive_frequency():
    af = AdaptiveFrequency(threshold=0.5, snr_poor=5.0, max_skips=2)
    d = torch.ones(100)
    assert af.should_send(0, d, snr_db=20.0)  # first upload always sent
    assert not af.should_send(1, 0.1 * d, snr_db=20.0)  # tiny update -> skip
    assert af.should_send(1, 2 * d, snr_db=2.0)  # large update is worth a poor link
    assert not af.should_send(2, 0.8 * d, snr_db=2.0)  # below average + poor channel
    assert af.should_send(2, 0.8 * d, snr_db=20.0)  # same update, good channel -> send
    # staleness bound: at most max_skips consecutive skips
    assert not af.should_send(3, 0.01 * d, snr_db=20.0)
    assert not af.should_send(3, 0.01 * d, snr_db=20.0)
    assert af.should_send(3, 0.01 * d, snr_db=20.0)
    assert af.skipped == 4 and af.sent == 4
