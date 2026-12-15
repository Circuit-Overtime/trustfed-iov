"""Dynamic multi-factor trust evaluation for vehicular federated learning.

Each vehicle ``i`` carries a trust value :math:`T_i \\in [0, 1]` that is updated
after every round from five behavioural factors observed by the RSU / edge
server:

* **forwarding** - fraction of V2V packets the vehicle relayed when asked to
  (detects selfish / black-hole nodes, cf. Mármol & Pérez 2012);
* **model_quality** - agreement of the uploaded update with a server-side
  reference update computed on a small clean root dataset (FLTrust,
  Cao et al., NDSS 2021), see :func:`model_quality`;
* **reliability** - fraction of successful uploads (communication reliability);
* **mobility** - predicted stability of the vehicle's RSU association;
* **participation** - historical participation ratio, see
  :func:`participation_ratio`.

The instantaneous ("raw") trust is a weighted sum of the factors

.. math:: r_i = \\sum_k w_k f_{i,k}, \\qquad \\sum_k w_k = 1,

gated by the model-quality factor (a vehicle whose update is clearly
adversarial cannot compensate with good networking behaviour):

.. math:: r_i \\leftarrow r_i \\cdot \\min(1, q_i / q_{crit}).

The trust value is then smoothed with an exponential moving average (EMA)
whose memory depends on the direction of the change (**asymmetric update**):

.. math::

    T_i \\leftarrow \\lambda T_i + (1 - \\lambda) r_i, \\qquad
    \\lambda = \\begin{cases} \\lambda_{up} = \\text{ema} & r_i \\ge T_i \\\\
                              \\lambda_{down} = \\text{ema}^2 & r_i < T_i \\end{cases}

Because :math:`\\lambda_{down} < \\lambda_{up}`, misbehaviour lowers trust faster
than good behaviour restores it ("trust is hard to earn and easy to lose"),
which limits on-off / oscillating attacks (Sun et al., IEEE JSAC 2006).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

FACTORS: tuple[str, ...] = ("forwarding", "model_quality", "reliability", "mobility", "participation")

#: Model-quality level below which raw trust is scaled down proportionally.
QUALITY_CRITICAL: float = 0.15


class TrustEvaluator:
    """Maintain dynamic trust scores for ``num_vehicles`` vehicles.

    Parameters
    ----------
    num_vehicles:
        Number of vehicles in the network.
    weights:
        Factor weights ``{"forwarding", "model_quality", "reliability",
        "mobility", "participation"}``; normalised to sum to one. Missing
        factors get weight 0.
    ema:
        Memory of the EMA used when trust increases (``SecurityConfig.trust_ema``).
    init:
        Initial trust of every vehicle (neutral prior).
    down_ema:
        Memory used when trust decreases; defaults to ``ema**2`` (faster drop).
    quality_critical:
        Gate threshold :math:`q_{crit}` on the model-quality factor.
    quality_memory:
        The model-quality factor accumulates evidence over rounds,
        :math:`q_i \\leftarrow m q_i + (1-m) \\hat q_i`, so that one atypical
        (e.g. strongly non-IID) honest update cannot trip the quality gate,
        while an attacker that is consistently rejected reaches it within two
        to three observations. ``0`` disables the smoothing.
    """

    def __init__(
        self,
        num_vehicles: int,
        weights: dict[str, float],
        ema: float = 0.6,
        init: float = 0.5,
        down_ema: float | None = None,
        quality_critical: float = QUALITY_CRITICAL,
        quality_memory: float = 0.5,
    ) -> None:
        if not 0.0 <= ema < 1.0:
            raise ValueError("ema must be in [0, 1)")
        unknown = set(weights) - set(FACTORS)
        if unknown:
            raise KeyError(f"unknown trust factors: {sorted(unknown)}")
        w = np.array([max(float(weights.get(k, 0.0)), 0.0) for k in FACTORS])
        if w.sum() <= 0:
            raise ValueError("trust weights must have a positive sum")
        self.num_vehicles = int(num_vehicles)
        self.weights = dict(zip(FACTORS, (w / w.sum()).tolist()))
        self.ema_up = float(ema)
        self.ema_down = float(ema**2 if down_ema is None else down_ema)
        self.quality_critical = float(quality_critical)
        if not 0.0 <= quality_memory < 1.0:
            raise ValueError("quality_memory must be in [0, 1)")
        self.quality_memory = float(quality_memory)
        self.init = float(init)
        self._trust = np.full(self.num_vehicles, self.init, dtype=np.float64)
        self._factors = [dict.fromkeys(FACTORS, self.init) for _ in range(self.num_vehicles)]
        self._raw = np.full(self.num_vehicles, self.init, dtype=np.float64)

    # ------------------------------------------------------------------ update
    def raw_trust(self, factors: dict[str, float]) -> float:
        """Instantaneous trust from one set of factor observations."""
        r = sum(self.weights[k] * float(np.clip(factors[k], 0.0, 1.0)) for k in FACTORS)
        q = float(np.clip(factors["model_quality"], 0.0, 1.0))
        if self.quality_critical > 0 and self.weights["model_quality"] > 0:
            r *= min(1.0, q / self.quality_critical)
        return float(np.clip(r, 0.0, 1.0))

    def update(
        self,
        vid: int,
        *,
        forwarding: float | None,
        model_quality: float | None,
        reliability: float | None,
        mobility: float | None,
        participation: float | None,
    ) -> float:
        """Fold one round of observations into the trust of ``vid``.

        Every factor must lie in ``[0, 1]`` (values are clipped). Passing
        ``None`` for a factor re-uses its last observed value, e.g. for
        vehicles that were not selected and therefore produced no update.

        Returns
        -------
        float
            The new trust value.
        """
        obs = {
            "forwarding": forwarding,
            "model_quality": model_quality,
            "reliability": reliability,
            "mobility": mobility,
            "participation": participation,
        }
        f = self._factors[vid]
        for k, v in obs.items():
            if v is None:
                continue
            v = float(np.clip(v, 0.0, 1.0))
            if k == "model_quality":
                m = self.quality_memory
                v = m * f[k] + (1.0 - m) * v
            f[k] = v
        r = self.raw_trust(f)
        self._raw[vid] = r
        t = self._trust[vid]
        lam = self.ema_up if r >= t else self.ema_down
        self._trust[vid] = float(np.clip(lam * t + (1.0 - lam) * r, 0.0, 1.0))
        return float(self._trust[vid])

    def penalise(self, vid: int, amount: float) -> None:
        """Subtract ``amount`` from the trust of ``vid`` (e.g. dropped upload)."""
        self._trust[vid] = float(np.clip(self._trust[vid] - amount, 0.0, 1.0))

    # ----------------------------------------------------------------- queries
    def score(self, vid: int) -> float:
        return float(self._trust[vid])

    def scores(self) -> np.ndarray:
        """Copy of all trust values, shape ``(num_vehicles,)``."""
        return self._trust.copy()

    def factors(self, vid: int) -> dict:
        """Last observed factor values of ``vid`` plus its raw and smoothed trust."""
        d = dict(self._factors[vid])
        d["raw"] = float(self._raw[vid])
        d["trust"] = float(self._trust[vid])
        return d


def model_quality(
    deltas: torch.Tensor,
    reference: torch.Tensor,
    norm_anchor: str = "median",
    tolerance: float = 2.0,
) -> np.ndarray:
    """FLTrust-style quality score of client updates, in ``[0, 1]``.

    .. math::

        q_i = \\mathrm{ReLU}(\\cos(\\Delta_i, \\Delta_0)) \\cdot
              \\exp\\big(-\\max(0, |\\ln(\\lVert\\Delta_i\\rVert / \\rho)| - \\ln \\tau)\\big)

    The first term is the direction score of FLTrust (Cao et al., NDSS 2021):
    updates pointing away from the server reference :math:`\\Delta_0` (sign
    flipping, random noise) get zero. The second, *magnitude-consistency*,
    term is 1 while the norm is within a factor :math:`\\tau` of the anchor
    norm :math:`\\rho` and decays as the ratio grows, catching scaling /
    model-replacement attacks (Bagdasaryan et al., AISTATS 2020) and near-zero
    free-rider updates (Lin et al., 2019).

    Parameters
    ----------
    deltas:
        ``(n, d)`` client updates.
    reference:
        ``(d,)`` reference update trained by the server on the root dataset.
    norm_anchor:
        ``"median"`` (default) uses the median client norm as :math:`\\rho`
        when ``n >= 3`` - robust to a minority of attackers and insensitive to
        the different number of local steps on the root vs. client data;
        ``"reference"`` uses :math:`\\lVert\\Delta_0\\rVert`.
    tolerance:
        Norm ratio :math:`\\tau \\ge 1` that is not penalised.
    """
    deltas = deltas.detach().to(torch.float64)
    if deltas.dim() == 1:
        deltas = deltas.unsqueeze(0)
    ref = reference.detach().to(torch.float64).reshape(-1)
    eps = 1e-12
    norms = deltas.norm(dim=1)
    ref_norm = ref.norm()
    cos = (deltas @ ref) / (norms * ref_norm + eps)
    direction = torch.clamp(cos, min=0.0)
    if norm_anchor == "median" and deltas.shape[0] >= 3:
        anchor = norms.median()
    elif norm_anchor in ("median", "reference"):
        anchor = ref_norm
    else:
        raise ValueError(f"unknown norm_anchor: {norm_anchor}")
    ratio = (norms + eps) / (anchor + eps)
    excess = torch.clamp(ratio.log().abs() - np.log(max(tolerance, 1.0)), min=0.0)
    magnitude = torch.exp(-excess)
    q = (direction * magnitude).clamp(0.0, 1.0)
    return q.cpu().numpy().astype(np.float64)


def participation_ratio(
    selected_counts: Sequence[float] | np.ndarray, rounds_elapsed: int, expected_rate: float = 1.0
) -> np.ndarray:
    """Historical participation factor relative to the expected selection rate.

    ``count_i / (rounds * expected_rate)`` clipped to ``[0, 1]``: a vehicle that
    has been available as often as an average vehicle scores 1. Normalising by
    the expected rate matters when only a fraction of the fleet is selected per
    round; the absolute ratio ``count_i / rounds`` would otherwise penalise every
    vehicle and, with trust-based selection, create a feedback loop in which
    unselected vehicles lose trust and are selected even less often.
    Before the first round (``rounds_elapsed == 0``) every vehicle gets 0.5
    (neutral prior).
    """
    c = np.asarray(selected_counts, dtype=np.float64)
    if rounds_elapsed <= 0:
        return np.full_like(c, 0.5)
    rate = max(float(expected_rate), 1e-9)
    return np.clip(c / (float(rounds_elapsed) * rate), 0.0, 1.0)
