"""Trust-weighted and Byzantine-robust aggregation rules.

All functions operate on stacked flat updates ``deltas`` of shape ``(n, d)``.

* :func:`trust_weights` - TrustFed weighting :math:`w_i \\propto \\alpha T_i +
  \\beta E_i + \\gamma D_i`.
* :func:`coordinate_median` / :func:`trimmed_mean` - coordinate-wise robust
  statistics (Yin et al., ICML 2018).
* :func:`krum` - Krum / Multi-Krum (Blanchard et al., NeurIPS 2017).
* :func:`robust_aggregate` - dispatcher used by the edge servers.

For ``trust_weighted`` every update is additionally clipped to the median
update norm before the weighted average (norm-bounding defence, Sun et al.,
"Can you really backdoor federated learning?", 2019): an attacker with a
non-zero weight can then shift the aggregate by at most
``w_i * median_norm``, so scaled / model-replacement updates lose their
amplification.
"""

from __future__ import annotations

import numpy as np
import torch

from trustfed.config import SecurityConfig

METHODS = ("fedavg", "median", "trimmed_mean", "krum", "trust_weighted")


def trust_weights(
    trust,
    energy,
    quality,
    alpha: float,
    beta: float,
    gamma: float,
    threshold: float | None = SecurityConfig.trust_threshold,
) -> np.ndarray:
    """Normalised aggregation weights :math:`w_i = (\\alpha T_i + \\beta E_i + \\gamma D_i) / Z`.

    Clients whose trust is below ``threshold`` (default: the
    ``SecurityConfig`` default, pass ``cfg.trust_threshold`` explicitly or
    ``None`` to disable) receive weight 0. If all raw
    weights are zero an all-zero vector is returned (nothing trustworthy to
    aggregate) - callers should then keep the current model.
    """
    t = np.asarray(trust, dtype=np.float64).reshape(-1)
    e = np.asarray(energy, dtype=np.float64).reshape(-1)
    q = np.asarray(quality, dtype=np.float64).reshape(-1)
    w = alpha * np.clip(t, 0, 1) + beta * np.clip(e, 0, 1) + gamma * np.clip(q, 0, 1)
    if threshold is not None:
        w = np.where(t < threshold, 0.0, w)
    w = np.clip(w, 0.0, None)
    total = w.sum()
    return w / total if total > 0 else np.zeros_like(w)


def coordinate_median(deltas: torch.Tensor) -> torch.Tensor:
    """Coordinate-wise median (mean of the two middle values for even ``n``)."""
    if deltas.shape[0] == 1:
        return deltas[0].clone()
    n = deltas.shape[0]
    # sort-based median: torch.quantile is limited to 16M input elements
    s, _ = torch.sort(deltas.to(torch.float64), dim=0)
    mid = n // 2
    med = s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])
    return med.to(deltas.dtype)


def trimmed_mean(deltas: torch.Tensor, ratio: float) -> torch.Tensor:
    """Coordinate-wise trimmed mean removing ``floor(ratio * n)`` values at each end."""
    n = deltas.shape[0]
    b = int(np.floor(ratio * n))
    b = min(b, (n - 1) // 2)
    if b == 0:
        return deltas.mean(dim=0)
    s, _ = torch.sort(deltas, dim=0)
    return s[b : n - b].mean(dim=0)


def krum(deltas: torch.Tensor, num_byzantine: int, multi: int = 1) -> tuple[torch.Tensor, np.ndarray]:
    """Krum / Multi-Krum aggregation (Blanchard et al., 2017).

    Every update is scored by the sum of squared distances to its
    ``n - f - 2`` nearest neighbours; the ``multi`` lowest-scoring updates are
    averaged (``multi=1`` is plain Krum).

    Returns
    -------
    (aggregate, chosen_indices)
    """
    n = deltas.shape[0]
    multi = int(np.clip(multi, 1, n))
    if n <= 2:
        chosen = np.arange(n)[:multi]
        return deltas[chosen].mean(dim=0), chosen
    x = deltas.to(torch.float64)
    sq = (x * x).sum(dim=1)
    dist = (sq[:, None] + sq[None, :] - 2.0 * x @ x.T).clamp(min=0.0)
    nb = int(np.clip(n - int(num_byzantine) - 2, 1, n - 1))
    dist.fill_diagonal_(float("inf"))
    closest, _ = torch.topk(dist, nb, dim=1, largest=False)
    score = closest.sum(dim=1).cpu().numpy()
    chosen = np.argsort(score, kind="stable")[:multi]
    return deltas[torch.as_tensor(chosen)].mean(dim=0), chosen


def clip_to_median_norm(deltas: torch.Tensor) -> torch.Tensor:
    """Scale every row so its L2 norm is at most the median row norm."""
    norms = deltas.norm(dim=1)
    med = norms.median()
    factor = torch.clamp(med / (norms + 1e-12), max=1.0)
    return deltas * factor[:, None]


def robust_aggregate(
    method: str,
    deltas: torch.Tensor,
    num_samples: np.ndarray,
    weights: np.ndarray | None,
    cfg: SecurityConfig,
) -> tuple[torch.Tensor, np.ndarray]:
    """Aggregate client updates with the given rule.

    Parameters
    ----------
    method:
        ``fedavg`` (sample-weighted mean), ``median``, ``trimmed_mean``
        (ratio ``cfg.trim_ratio``), ``krum`` (Multi-Krum with
        ``f = floor(cfg.trim_ratio * n)`` assumed attackers and ``m = n - f``
        selected updates) or ``trust_weighted`` (median-norm clipping + weights
        from :func:`trust_weights`; falls back to sample weights if
        ``weights`` is ``None``).
    deltas:
        ``(n, d)`` updates.
    num_samples:
        ``(n,)`` local dataset sizes.
    weights:
        Optional ``(n,)`` trust weights.

    Returns
    -------
    (aggregated delta ``(d,)``, effective per-client weights ``(n,)``)
    """
    if method not in METHODS:
        raise ValueError(f"unknown aggregation method: {method}")
    if deltas.dim() != 2 or deltas.shape[0] == 0:
        raise ValueError("deltas must be a non-empty (n, d) tensor")
    n = deltas.shape[0]
    ns = np.asarray(num_samples, dtype=np.float64).reshape(-1)
    sample_w = ns / ns.sum() if ns.sum() > 0 else np.full(n, 1.0 / n)

    if method == "fedavg":
        w = sample_w
        agg = (deltas * torch.as_tensor(w, dtype=deltas.dtype)[:, None]).sum(dim=0)
        return agg, w
    if method == "median":
        return coordinate_median(deltas), np.full(n, 1.0 / n)
    if method == "trimmed_mean":
        return trimmed_mean(deltas, cfg.trim_ratio), np.full(n, 1.0 / n)
    if method == "krum":
        f = int(np.floor(cfg.trim_ratio * n))
        agg, chosen = krum(deltas, f, multi=max(1, n - f))
        w = np.zeros(n)
        w[chosen] = 1.0 / len(chosen)
        return agg, w

    # trust_weighted
    w = sample_w if weights is None else np.clip(np.asarray(weights, dtype=np.float64).reshape(-1), 0, None)
    if w.shape[0] != n:
        raise ValueError("weights must have one entry per client")
    total = w.sum()
    if total <= 0:
        return torch.zeros_like(deltas[0]), np.zeros(n)
    w = w / total
    clipped = clip_to_median_norm(deltas)
    agg = (clipped * torch.as_tensor(w, dtype=deltas.dtype)[:, None]).sum(dim=0)
    return agg, w
