"""Trust- and energy-aware client selection.

Strategies (``SecurityConfig.selection``):

* ``random`` - uniform sampling without replacement (FedAvg, McMahan et al. 2017);
* ``trust`` - score :math:`s_i = T_i`;
* ``energy`` - score :math:`s_i = E_i`;
* ``trust_energy`` - :math:`s_i = (\\alpha T_i + \\beta E_i + \\sigma S_i) /
  (\\alpha + \\beta + \\sigma)` with mobility stability :math:`S_i` and
  :math:`\\sigma` = :data:`STABILITY_WEIGHT`.

For all non-random strategies vehicles with :math:`T_i <` ``trust_threshold``
are excluded. Among the remaining vehicles selection is *stochastic* to keep
exploring: ``Binomial(k, epsilon)`` slots are filled uniformly at random
(epsilon-greedy) and the rest by softmax sampling without replacement with
temperature ``temperature``, implemented with the Gumbel-top-k trick
(Kool et al., ICML 2019). This avoids starving new or temporarily unlucky
vehicles (exploration/exploitation as in multi-armed-bandit client selection,
e.g. Lai et al., Oort, OSDI 2021).
"""

from __future__ import annotations

import numpy as np

from trustfed.config import SecurityConfig

STRATEGIES = ("random", "trust", "energy", "trust_energy")
#: Weight of mobility stability in the ``trust_energy`` selection score.
STABILITY_WEIGHT = 0.2


def _align(arr: np.ndarray | None, candidates: np.ndarray, default: float) -> np.ndarray:
    """Return ``arr`` values for ``candidates``.

    ``arr`` may either be aligned with ``candidates`` (same length) or be a
    full per-vehicle array indexed by vehicle id.
    """
    if arr is None:
        return np.full(len(candidates), default, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.shape[0] == candidates.shape[0]:
        return a
    if candidates.size and candidates.max() >= a.shape[0]:
        raise ValueError("score array neither aligned with candidates nor indexed by vehicle id")
    return a[candidates]


class ClientSelector:
    """Select up to ``k`` vehicles per round.

    Parameters
    ----------
    cfg:
        Security configuration (``selection``, ``trust_threshold``, ``alpha``, ``beta``).
    rng:
        Numpy generator; selection is deterministic given its state.
    epsilon:
        Probability that a slot is filled by uniform exploration.
    temperature:
        Softmax temperature over scores in ``[0, 1]``; lower is greedier.
    """

    def __init__(
        self,
        cfg: SecurityConfig,
        rng: np.random.Generator,
        epsilon: float = 0.1,
        temperature: float = 0.1,
    ) -> None:
        if cfg.selection not in STRATEGIES:
            raise ValueError(f"unknown selection strategy: {cfg.selection}")
        self.cfg = cfg
        self.rng = rng
        self.epsilon = float(epsilon)
        self.temperature = float(temperature)

    def scores(self, trust: np.ndarray, energy: np.ndarray, stability: np.ndarray) -> np.ndarray:
        """Selection score of each (aligned) candidate."""
        s = self.cfg.selection
        if s == "trust":
            return trust
        if s == "energy":
            return energy
        if s == "trust_energy":
            a, b, g = self.cfg.alpha, self.cfg.beta, STABILITY_WEIGHT
            return (a * trust + b * energy + g * stability) / (a + b + g)
        return np.ones_like(trust)

    def select(
        self,
        candidates: np.ndarray,
        k: int,
        trust: np.ndarray | None,
        energy: np.ndarray | None,
        stability: np.ndarray | None,
    ) -> np.ndarray:
        """Return the sorted vehicle ids selected for this round.

        At most ``min(k, #eligible)`` ids are returned; the result can be
        empty if every candidate is below the trust threshold.
        """
        cand = np.asarray(candidates, dtype=np.int64).reshape(-1)
        k = int(max(0, k))
        if cand.size == 0 or k == 0:
            return np.empty(0, dtype=np.int64)
        if self.cfg.selection == "random":
            m = min(k, cand.size)
            return np.sort(self.rng.choice(cand, size=m, replace=False))

        t = _align(trust, cand, 0.5)
        e = _align(energy, cand, 0.5)
        st = _align(stability, cand, 0.5)
        keep = t >= self.cfg.trust_threshold
        pool = cand[keep]
        score = self.scores(t, e, st)[keep]
        if pool.size == 0:
            return np.empty(0, dtype=np.int64)
        m = min(k, pool.size)
        n_explore = int(self.rng.binomial(m, self.epsilon)) if self.epsilon > 0 else 0
        n_exploit = m - n_explore
        # softmax sampling without replacement via Gumbel-top-k
        keys = score / max(self.temperature, 1e-8) + self.rng.gumbel(size=pool.size)
        order = np.argsort(-keys, kind="stable")
        chosen = order[:n_exploit]
        if n_explore:
            rest = order[n_exploit:]
            chosen = np.concatenate([chosen, self.rng.choice(rest, size=n_explore, replace=False)])
        return np.sort(pool[chosen])
