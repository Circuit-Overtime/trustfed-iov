"""Vehicle-side local training for the supported federated optimisers.

All algorithms run ``cfg.local_epochs`` epochs of mini-batch SGD (learning rate
``cfg.lr``, heavy-ball momentum ``cfg.momentum``) on the local data, starting
from the current global model ``w_g``.  They differ in the local objective /
gradient that is followed:

FedAvg (McMahan et al., AISTATS 2017)
    plain empirical risk ``L_i(w)``.
FedProx (Li et al., MLSys 2020)
    ``L_i(w) + mu/2 * ||w - w_g||^2``  (``cfg.prox_mu``).
FedNova (Wang et al., NeurIPS 2020)
    plain SGD locally; the client additionally reports its normalising factor
    ``a_i = ||a_i||_1`` (``extra["a"]``), which for SGD with momentum ``rho``
    and ``tau`` steps is ``[tau - rho(1 - rho^tau)/(1 - rho)] / (1 - rho)``
    (``= tau`` without momentum), so that the server can normalise updates.
FedDyn (Acar et al., ICLR 2021)
    ``L_i(w) - <g_i, w> + alpha/2 * ||w - w_g||^2`` where ``g_i`` (stored in
    ``client_state["h"]``) is the client's previous gradient state.  After
    training ``g_i <- g_i - alpha * (w_i - w_g)``.
SCAFFOLD (Karimireddy et al., ICML 2020)
    corrected gradient ``grad L_i(w) - c_i + c`` with server control variate
    ``c`` (``server_state["c"]``) and client control variate ``c_i``
    (``client_state["c"]``).  Option II update
    ``c_i^+ = c_i - c + (w_g - w_i) / (K * lr)``; the difference
    ``c_i^+ - c_i`` is returned in ``extra["c_delta"]``.  With momentum, the
    effective step count ``a_i`` replaces ``K``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from trustfed.config import FLConfig
from trustfed.types import ClientUpdate
from trustfed.utils import get_flat_params, set_flat_params

ALGORITHMS = ("fedavg", "fedprox", "fednova", "feddyn", "scaffold")


def effective_steps(tau: int, momentum: float) -> float:
    """FedNova normalising factor ``||a_i||_1`` for SGD with heavy-ball momentum."""
    if tau <= 0:
        return 0.0
    if momentum <= 0:
        return float(tau)
    rho = momentum
    return float((tau - rho * (1 - rho**tau) / (1 - rho)) / (1 - rho))


def _split_like(flat: torch.Tensor, params: list[torch.Tensor]) -> list[torch.Tensor]:
    out, offset = [], 0
    for p in params:
        n = p.numel()
        out.append(flat[offset : offset + n].view_as(p))
        offset += n
    return out


class LocalTrainer:
    """Runs local training on one vehicle and produces a :class:`ClientUpdate`.

    Parameters
    ----------
    cfg : FLConfig
        Uses ``algorithm``, ``lr``, ``momentum``, ``local_epochs``,
        ``batch_size``, ``prox_mu`` and ``dyn_alpha``.
    device : torch device string.
    """

    def __init__(self, cfg: FLConfig, device: str = "cpu"):
        algo = cfg.algorithm.lower()
        if algo not in ALGORITHMS:
            raise ValueError(f"unknown FL algorithm {cfg.algorithm!r}; choose from {ALGORITHMS}")
        self.cfg = cfg
        self.algorithm = algo
        self.device = torch.device(device)

    def train(
        self,
        model: nn.Module,
        global_vec: torch.Tensor,
        X: np.ndarray,
        y: np.ndarray,
        client_state: dict,
        server_state: dict,
        rng: np.random.Generator,
    ) -> ClientUpdate:
        """Train ``model`` from ``global_vec`` on ``(X, y)``.

        ``client_state`` is mutated in place (FedDyn ``"h"``, SCAFFOLD ``"c"``).

        Returns
        -------
        ClientUpdate with ``delta = w_local - w_global`` (CPU float32),
        ``num_steps = tau`` and algorithm-specific ``extra`` entries.
        """
        cfg = self.cfg
        model.to(self.device)
        global_vec = global_vec.detach().to(torch.float32).cpu()
        set_flat_params(model, global_vec.to(self.device))
        dim = global_vec.numel()
        n = len(y)
        if n == 0:
            extra = {"a": 0.0}
            if self.algorithm == "scaffold":
                extra["c_delta"] = torch.zeros(dim)
            return ClientUpdate(-1, torch.zeros(dim), 0, 0.0, 0, extra)

        params = [p for p in model.parameters()]
        w_g = _split_like(global_vec.to(self.device), params)
        corr: list[torch.Tensor] | None = None  # constant gradient correction term
        if self.algorithm == "scaffold":
            c = server_state.get("c")
            c = torch.zeros(dim) if c is None else c.detach().cpu().float()
            c_i = client_state.get("c")
            c_i = torch.zeros(dim) if c_i is None else c_i
            corr = _split_like((c - c_i).to(self.device), params)
        elif self.algorithm == "feddyn":
            h = client_state.get("h")
            h = torch.zeros(dim) if h is None else h
            corr = _split_like((-h).to(self.device), params)

        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.long, device=self.device)
        opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        tau, loss_sum = 0, 0.0
        bs = max(1, int(cfg.batch_size))
        for _ in range(max(1, int(cfg.local_epochs))):
            perm = torch.as_tensor(rng.permutation(n), device=self.device)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                opt.zero_grad(set_to_none=False)
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                with torch.no_grad():
                    self._modify_grads(params, w_g, corr)
                opt.step()
                tau += 1
                loss_sum += float(loss.item())

        w_local = get_flat_params(model).cpu()
        delta = w_local - global_vec
        a_i = effective_steps(tau, cfg.momentum)
        extra: dict = {"a": a_i}
        if self.algorithm == "scaffold":
            # Option II: c_i+ = c_i - c + (w_g - w_i) / (K * lr)
            c_new = c_i - c - delta / (a_i * cfg.lr)
            extra["c_delta"] = c_new - c_i
            client_state["c"] = c_new
        elif self.algorithm == "feddyn":
            client_state["h"] = h - cfg.dyn_alpha * delta
        return ClientUpdate(
            vid=-1,
            delta=delta,
            num_samples=n,
            train_loss=loss_sum / max(tau, 1),
            num_steps=tau,
            extra=extra,
        )

    def _modify_grads(
        self, params: list[torch.Tensor], w_g: list[torch.Tensor], corr: list[torch.Tensor] | None
    ) -> None:
        algo, cfg = self.algorithm, self.cfg
        if algo == "fedprox" and cfg.prox_mu > 0:
            for p, g in zip(params, w_g):
                p.grad.add_(p - g, alpha=cfg.prox_mu)
        elif algo == "feddyn":
            for p, g, cr in zip(params, w_g, corr):
                p.grad.add_(cr).add_(p - g, alpha=cfg.dyn_alpha)
        elif algo == "scaffold":
            for p, cr in zip(params, corr):
                p.grad.add_(cr)
