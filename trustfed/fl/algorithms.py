"""Server-side aggregation rules of the federated optimisers.

Every rule receives the current global parameter vector ``w`` and a list of
client updates ``delta_i = w_i - w`` and returns the new global vector.  The
aggregation weights ``p_i`` are proportional to the local sample counts
``n_i`` unless explicit ``weights`` are passed (e.g. the trust weights
``w_i = a*T_i + b*E_i + g*D_i`` of TrustFed-IoV), in which case they are
normalised to sum to one.

FedAvg / FedProx (McMahan et al. 2017; Li et al. 2020)
    ``w <- w + sum_i p_i delta_i``.
FedNova (Wang et al., NeurIPS 2020)
    normalised averaging: ``d_i = delta_i / a_i``, effective step count
    ``tau_eff = sum_i p_i a_i`` and ``w <- w + tau_eff * sum_i p_i d_i``.
    This removes the objective inconsistency caused by heterogeneous numbers
    of local steps.
FedDyn (Acar et al., ICLR 2021)
    server state ``h <- h - alpha/m * sum_{i in P} delta_i`` and
    ``w <- mean_{i in P}(w_i) - h / alpha``.
SCAFFOLD (Karimireddy et al., ICML 2020)
    ``w <- w + eta_g * sum_i p_i delta_i`` (``eta_g = 1``) and
    ``c <- c + |S|/N * mean_{i in S} c_delta_i``.

``m`` / ``N`` is the *total* number of clients in the federation.  Pass it as
``num_clients`` to :func:`get_algorithm`; when omitted, the number of updates
received in the round is used (full-participation assumption).
"""

from __future__ import annotations

import numpy as np
import torch

from trustfed.config import FLConfig
from trustfed.types import ClientUpdate


def _normalised_weights(updates: list[ClientUpdate], weights: np.ndarray | None) -> torch.Tensor:
    if weights is None:
        w = np.array([max(u.num_samples, 0) for u in updates], dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0, None)
        if len(w) != len(updates):
            raise ValueError(f"got {len(w)} weights for {len(updates)} updates")
    s = w.sum()
    w = w / s if s > 0 else np.full(len(updates), 1.0 / len(updates))
    return torch.as_tensor(w, dtype=torch.float32)


def _stack(updates: list[ClientUpdate]) -> torch.Tensor:
    return torch.stack([u.delta.detach().cpu().float().reshape(-1) for u in updates])


class ServerAlgorithm:
    """FedAvg aggregation; base class of the other server rules.

    Attributes
    ----------
    name : algorithm name.
    state : server state passed to clients as ``server_state``.
    """

    name = "fedavg"

    def __init__(self, cfg: FLConfig, dim: int, num_clients: int | None = None):
        self.cfg = cfg
        self.dim = dim
        self.num_clients = num_clients
        self.state: dict = {}

    def _total_clients(self, n_updates: int) -> int:
        return max(self.num_clients or n_updates, n_updates)

    def weighted_delta(self, updates: list[ClientUpdate], weights: np.ndarray | None) -> torch.Tensor:
        p = _normalised_weights(updates, weights)
        return (p[:, None] * _stack(updates)).sum(0)

    def aggregate(
        self, global_vec: torch.Tensor, updates: list[ClientUpdate], weights: np.ndarray | None = None
    ) -> torch.Tensor:
        """Return the new global parameter vector (unchanged if ``updates`` is empty)."""
        if not updates:
            return global_vec.clone()
        return global_vec + self.weighted_delta(updates, weights).to(global_vec)


def _accepted(updates: list[ClientUpdate], weights: np.ndarray | None) -> list[bool]:
    """Updates that take part in the aggregate (all of them, or those with weight > 0)."""
    if weights is None:
        return [True] * len(updates)
    w = np.asarray(weights, dtype=float).reshape(-1)
    return [bool(x > 0) for x in w]


def _participant_delta_sum(updates: list[ClientUpdate], weights: np.ndarray | None) -> torch.Tensor:
    """Sum of the participants' model deltas, used by the FedDyn server state.

    Hierarchical / secure aggregation points cannot forward individual deltas,
    so they report ``extra["delta_sum"]`` (sum over the clients they accepted)
    and ``extra``-less updates fall back to their own delta. Updates with zero
    weight (e.g. rejected by the trust model) are excluded.
    """
    total = torch.zeros_like(updates[0].delta, dtype=torch.float32)
    for u, k in zip(updates, _accepted(updates, weights)):
        if not k:
            continue
        ds = u.extra.get("delta_sum")
        total += (u.delta if ds is None else ds).detach().cpu().float()
    return total


class FedProx(ServerAlgorithm):
    """FedProx uses FedAvg aggregation; the proximal term lives on the client."""

    name = "fedprox"


class FedNova(ServerAlgorithm):
    """Normalised averaging (Wang et al., 2020)."""

    name = "fednova"

    def aggregate(self, global_vec, updates, weights=None):
        if not updates:
            return global_vec.clone()
        p = _normalised_weights(updates, weights)
        a = torch.tensor(
            [float(u.extra.get("a", u.num_steps)) for u in updates], dtype=torch.float32
        ).clamp_min(1e-12)
        d = _stack(updates) / a[:, None]
        tau_eff = float((p * a).sum())
        return global_vec + (tau_eff * (p[:, None] * d).sum(0)).to(global_vec)


class FedDyn(ServerAlgorithm):
    """Dynamic regularisation (Acar et al., 2021) with server state ``h``."""

    name = "feddyn"

    def __init__(self, cfg, dim, num_clients=None):
        super().__init__(cfg, dim, num_clients)
        self.state = {"h": torch.zeros(dim)}

    def aggregate(self, global_vec, updates, weights=None):
        if not updates:
            return global_vec.clone()
        alpha = self.cfg.dyn_alpha
        m = self._total_clients(len(updates))
        self.state["h"] = self.state["h"] - alpha / m * _participant_delta_sum(updates, weights)
        mean_delta = self.weighted_delta(updates, weights)
        return global_vec + (mean_delta - self.state["h"] / alpha).to(global_vec)


class Scaffold(ServerAlgorithm):
    """SCAFFOLD (Karimireddy et al., 2020) with global control variate ``c``."""

    name = "scaffold"

    def __init__(self, cfg, dim, num_clients=None, global_lr: float = 1.0):
        super().__init__(cfg, dim, num_clients)
        self.global_lr = global_lr
        self.state = {"c": torch.zeros(dim)}

    def aggregate(self, global_vec, updates, weights=None):
        if not updates:
            return global_vec.clone()
        n_total = self._total_clients(len(updates))
        keep = _accepted(updates, weights)
        c_sum = torch.zeros(self.dim)
        for u, k in zip(updates, keep):
            c = u.extra.get("c_delta")
            if k and c is not None:
                c_sum += c.detach().cpu().float()
        # c += |S|/N * mean_{i in S} c_delta_i  ==  c += (1/N) * sum_{i in S} c_delta_i,
        # where S only contains the updates that were accepted (non-zero weight).
        self.state["c"] = self.state["c"] + c_sum / n_total
        step = self.global_lr * self.weighted_delta(updates, weights)
        return global_vec + step.to(global_vec)


_REGISTRY = {
    "fedavg": ServerAlgorithm,
    "fedprox": FedProx,
    "fednova": FedNova,
    "feddyn": FedDyn,
    "scaffold": Scaffold,
}


def get_algorithm(name: str, cfg: FLConfig, dim: int, num_clients: int | None = None) -> ServerAlgorithm:
    """Create the server rule ``name`` for a model with ``dim`` parameters.

    ``num_clients`` is the total federation size ``N`` used by FedDyn and
    SCAFFOLD (defaults to the number of updates per round).
    """
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"unknown FL algorithm {name!r}; choose from {sorted(_REGISTRY)}")
    return _REGISTRY[key](cfg, dim, num_clients)
