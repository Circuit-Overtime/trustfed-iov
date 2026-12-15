"""Privacy mechanisms: differential privacy, Shamir secret sharing, secure aggregation.

Differential privacy
    :func:`clip_and_noise` implements the per-client Gaussian mechanism of
    DP-FedAvg (McMahan et al., "Learning differentially private recurrent
    language models", ICLR 2018): each update is clipped to L2 norm ``C`` and
    Gaussian noise :math:`\\mathcal N(0, \\sigma^2 C^2 I)` is added before
    upload (noise is added locally, so the server is not trusted either).

    :class:`RDPAccountant` tracks the privacy loss with Rényi DP (Mironov,
    CSF 2017). For the *sampled* Gaussian mechanism with sampling rate ``q``
    and noise multiplier :math:`\\sigma` it uses the exact numerical bound for
    integer orders :math:`\\alpha` (Mironov, Talwar & Zhang, 2019, Sec. 3.3):

    .. math::

        \\varepsilon_\\alpha = \\frac{1}{\\alpha - 1}\\log \\sum_{k=0}^{\\alpha}
            \\binom{\\alpha}{k} (1-q)^{\\alpha-k} q^k
            \\exp\\Big(\\frac{k^2 - k}{2\\sigma^2}\\Big),

    composes linearly over steps, and converts to :math:`(\\varepsilon, \\delta)`
    with the conversion of Canonne, Kamath & Steinke (NeurIPS 2020, Prop. 12),
    minimised over the orders :math:`\\alpha \\in \\{2, \\dots, 256\\}`.

Secure aggregation
    :class:`SecureAggregator` implements the pairwise-masking protocol of
    Bonawitz et al. ("Practical secure aggregation for privacy-preserving
    machine learning", CCS 2017) in simulation: every pair of clients agrees on
    a seed through a (toy) Diffie-Hellman exchange, expands it with a PRG
    (``torch.Generator``) into a mask that one client adds and the other
    subtracts, so all masks cancel in the sum. Each client's DH secret is
    Shamir-shared (Shamir, CACM 1979) among the group so that, if a client
    drops out after masking, any ``threshold`` survivors can reconstruct its
    secret and remove its dangling masks. Simplifications (documented for the
    report): masks are real-valued (a deployment works in a finite ring
    :math:`\\mathbb Z_{2^{32}}` on quantised updates), there is no self-mask /
    double-masking round, the DH group is the Mersenne prime :math:`2^{61}-1`
    (not cryptographically sized), and shares are held in one object instead of
    being encrypted to each peer.
"""

from __future__ import annotations

import math
import secrets

import numpy as np
import torch

MERSENNE_61 = 2**61 - 1
DEFAULT_ORDERS = tuple(range(2, 257))


# ---------------------------------------------------------------------- DP
def clip_and_noise(
    delta: torch.Tensor,
    clip: float,
    noise_multiplier: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Clip ``delta`` to L2 norm ``clip`` and add :math:`\\mathcal N(0, (\\sigma C)^2)` noise.

    Parameters
    ----------
    delta:
        Flat update.
    clip:
        Clipping bound :math:`C` (L2 sensitivity of one client's contribution).
    noise_multiplier:
        :math:`\\sigma`; the per-coordinate noise std is :math:`\\sigma C`.
    generator:
        Torch generator for reproducible noise.
    """
    if clip <= 0:
        raise ValueError("clip must be positive")
    norm = float(delta.norm())
    factor = min(1.0, clip / (norm + 1e-12))
    out = delta * factor
    if noise_multiplier > 0:
        noise = torch.randn(delta.shape, generator=generator, dtype=torch.float32)
        out = out + (noise * (noise_multiplier * clip)).to(delta.dtype)
    return out


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


def rdp_sampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP of order integer ``alpha`` of the sampled Gaussian mechanism (one step)."""
    if sigma <= 0:
        return math.inf
    if q <= 0:
        return 0.0
    if q >= 1.0:
        return alpha / (2.0 * sigma**2)
    log_q, log_1q = math.log(q), math.log1p(-q)
    terms = []
    for k in range(alpha + 1):
        log_binom = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        terms.append(log_binom + k * log_q + (alpha - k) * log_1q + (k * k - k) / (2.0 * sigma**2))
    return max(_logsumexp(terms), 0.0) / (alpha - 1)


class RDPAccountant:
    """Rényi-DP accountant for repeated sampled Gaussian mechanisms.

    Parameters
    ----------
    noise_multiplier:
        :math:`\\sigma` used by :func:`clip_and_noise`.
    sample_rate:
        Probability :math:`q` that a given vehicle participates in a round.
    orders:
        Integer RDP orders to optimise over.
    """

    def __init__(self, noise_multiplier: float, sample_rate: float, orders=DEFAULT_ORDERS) -> None:
        self.noise_multiplier = float(noise_multiplier)
        self.sample_rate = float(np.clip(sample_rate, 0.0, 1.0))
        self.orders = np.asarray(orders, dtype=np.int64)
        self._rdp_step = np.array(
            [rdp_sampled_gaussian(self.sample_rate, self.noise_multiplier, int(a)) for a in self.orders]
        )
        self.steps = 0

    def step(self, n: int = 1) -> None:
        """Record ``n`` more applications of the mechanism."""
        self.steps += int(n)

    def epsilon(self, delta: float) -> float:
        """Smallest :math:`\\varepsilon` such that the composition is :math:`(\\varepsilon, \\delta)`-DP."""
        if self.steps == 0:
            return 0.0
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        a = self.orders.astype(np.float64)
        rdp = self._rdp_step * self.steps
        with np.errstate(invalid="ignore", over="ignore"):
            eps = rdp + np.log1p(-1.0 / a) - (np.log(delta) + np.log(a)) / (a - 1.0)
        eps = eps[np.isfinite(eps)]
        return float(max(eps.min(), 0.0)) if eps.size else math.inf


# ------------------------------------------------------------------ Shamir
def _rand_below(prime: int, rng) -> int:
    if rng is None:
        return secrets.randbelow(prime)
    if isinstance(rng, np.random.Generator):
        hi, lo = int(rng.integers(0, 2**31)), int(rng.integers(0, 2**32))
        return ((hi << 32) | lo) % prime
    return int(rng.randrange(prime))


def shamir_split(secret: int, n: int, t: int, prime: int = MERSENNE_61, rng=None) -> list[tuple[int, int]]:
    """Split ``secret`` into ``n`` shares, any ``t`` of which reconstruct it.

    A random polynomial :math:`f` of degree ``t - 1`` over :math:`\\mathbb F_p`
    with :math:`f(0) = s` is evaluated at :math:`x = 1, \\dots, n`.

    Parameters
    ----------
    rng:
        ``np.random.Generator``, ``random.Random`` or ``None`` (``secrets``).
    """
    if not 1 <= t <= n:
        raise ValueError("need 1 <= t <= n")
    if not 0 <= secret < prime:
        raise ValueError("secret must be in [0, prime)")
    coeffs = [int(secret)] + [_rand_below(prime, rng) for _ in range(t - 1)]
    shares = []
    for x in range(1, n + 1):
        y = 0
        for c in reversed(coeffs):  # Horner
            y = (y * x + c) % prime
        shares.append((x, y))
    return shares


def shamir_reconstruct(shares: list[tuple[int, int]], prime: int = MERSENNE_61) -> int:
    """Lagrange interpolation at 0 from ``t`` (or more) distinct shares."""
    if not shares:
        raise ValueError("no shares")
    xs = [int(x) % prime for x, _ in shares]
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate share x-coordinates")
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        num, den = 1, 1
        for j, xj in enumerate(xs):
            if i != j:
                num = num * (-xj) % prime
                den = den * (xi - xj) % prime
        secret = (secret + int(yi) * num * pow(den, -1, prime)) % prime
    return secret


# -------------------------------------------------------- secure aggregation
class SecureAggregator:
    """Pairwise-masking secure aggregation with dropout recovery.

    Parameters
    ----------
    client_ids:
        Vehicles of the aggregation group (e.g. one RSU cell).
    dim:
        Length of the flat update vectors.
    threshold:
        Number of surviving clients needed to unmask. An ``int``, or a float in
        ``(0, 1]`` interpreted as a fraction of the group (rounded up).
    seed:
        Seed of the simulated key generation.
    mask_scale:
        Std of the Gaussian pseudo-random masks.
    """

    GENERATOR = 3  # base of the toy DH group modulo 2^61 - 1

    def __init__(
        self, client_ids: list[int], dim: int, threshold, seed: int, mask_scale: float = 1.0
    ) -> None:
        ids = [int(c) for c in client_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("client ids must be unique")
        self.client_ids = ids
        self.dim = int(dim)
        n = len(ids)
        if isinstance(threshold, float) and 0 < threshold <= 1:
            threshold = math.ceil(threshold * n)
        self.threshold = int(np.clip(int(threshold), 1, max(n, 1)))
        self.mask_scale = float(mask_scale)
        rng = np.random.default_rng(seed)
        p = MERSENNE_61
        # key agreement: secret sk_i, public pk_i = g^sk_i mod p, s_ij = pk_j^sk_i
        self._sk = {c: _rand_below(p - 2, rng) + 1 for c in ids}
        self.public_keys = {c: pow(self.GENERATOR, self._sk[c], p) for c in ids}
        # Shamir shares of every secret key; share k is held by ids[k]
        self._shares: dict[int, dict[int, tuple[int, int]]] = {}
        for c in ids:
            sh = shamir_split(self._sk[c], n, self.threshold, p, rng) if n else []
            self._shares[c] = {holder: s for holder, s in zip(ids, sh)}

    # ------------------------------------------------------------ helpers
    def _pair_seed(self, sk_i: int, j: int) -> int:
        return pow(self.public_keys[j], sk_i, MERSENNE_61)

    def _prg(self, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn(self.dim, generator=g, dtype=torch.float64) * self.mask_scale

    def _pair_mask(self, i: int, j: int, sk_i: int) -> torch.Tensor:
        """Mask term of client ``i`` for partner ``j``: +PRG if i<j else -PRG."""
        m = self._prg(self._pair_seed(sk_i, j))
        return m if i < j else -m

    # ---------------------------------------------------------------- API
    def mask(self, vid: int, vec: torch.Tensor) -> torch.Tensor:
        """Return the masked update :math:`y_i = x_i + \\sum_{j>i} m_{ij} - \\sum_{j<i} m_{ij}`."""
        if vid not in self._sk:
            raise KeyError(f"vehicle {vid} is not in this aggregation group")
        if vec.numel() != self.dim:
            raise ValueError("vector has the wrong dimension")
        y = vec.detach().reshape(-1).to(torch.float64).clone()
        for j in self.client_ids:
            if j != vid:
                y += self._pair_mask(vid, j, self._sk[vid])
        return y.to(vec.dtype)

    def unmask_sum(self, masked: dict[int, torch.Tensor], dropped: list[int]) -> torch.Tensor:
        """Sum of the true vectors of the surviving clients.

        Clients in ``dropped`` or missing from ``masked`` are treated as
        dropped; their secret keys are reconstructed from the survivors'
        Shamir shares and their pairwise masks removed.

        Raises
        ------
        RuntimeError
            If fewer than ``threshold`` clients survived.
        """
        dropped_set = set(int(d) for d in dropped) | (set(self.client_ids) - set(masked))
        survivors = [c for c in self.client_ids if c in masked and c not in dropped_set]
        if len(survivors) < self.threshold:
            raise RuntimeError(
                f"secure aggregation failed: {len(survivors)} survivors < threshold {self.threshold}"
            )
        total = torch.zeros(self.dim, dtype=torch.float64)
        for c in survivors:
            total += masked[c].detach().reshape(-1).to(torch.float64)
        holders = survivors[: self.threshold]
        for d in dropped_set:
            if d not in self._sk:
                continue
            sk_d = shamir_reconstruct([self._shares[d][h] for h in holders])
            for j in survivors:
                # survivor j added _pair_mask(j, d) = -_pair_mask(d, j) (shared DH seed,
                # opposite sign); recompute it from d's reconstructed key and cancel it.
                total += self._pair_mask(d, j, sk_d)
        out_dtype = next(iter(masked.values())).dtype if masked else torch.float32
        return total.to(out_dtype)
