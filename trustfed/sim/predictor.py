"""Learned vehicle-trajectory prediction for mobility-aware client selection.

A vehicle is only a useful FL participant if it stays inside its RSU's
coverage long enough to download the model, train and upload the update.
:class:`MobilityPredictor` forecasts future positions from the last
``history`` observations ``[x, y, vx, vy]`` with a small recurrent or
attention model:

* ``"gru"`` – gated recurrent unit (Cho et al., 2014),
* ``"lstm"`` – long short-term memory (Hochreiter & Schmidhuber, 1997),
* ``"transformer"`` – a one-layer Transformer encoder (Vaswani et al., 2017),
* ``"cv"`` – the classical **constant-velocity (CV)** extrapolation baseline
  (``"none"`` is accepted as a legacy alias of ``"cv"`` here).

Experiment configs select this with ``sim.predictor`` in ``gru | lstm |
transformer | cv``; ``sim.predictor: off`` disables mobility awareness
altogether (no predictor is built, every covered vehicle gets stability 1).

The networks use *direct multi-step* forecasting: from the encoded history they
output all ``train_horizon`` future offsets at once, expressed as a residual
over the CV extrapolation (so an untrained network degrades gracefully to CV).
Positions are normalised by the map size and offsets by their training
standard deviation. Horizons longer than ``train_horizon`` continue at the
last predicted per-step displacement.

From predicted positions, :meth:`MobilityPredictor.dwell_steps` estimates the
**RSU dwell time** (consecutive future steps inside coverage), and
:func:`mobility_stability` maps it to a ``[0, 1]`` score used by the trust
and selection modules.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

KINDS = ("gru", "lstm", "transformer", "cv")
_ALIASES = {"none": "cv"}
N_FEATURES = 6  # x, y, vx, vy (normalised) + offset to the last position


class _RNNHead(nn.Module):
    def __init__(self, cell: str, hidden: int, out: int):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(N_FEATURES, hidden, batch_first=True)
        self.head = nn.Linear(hidden, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(x)
        return self.head(h[:, -1])


class _TransformerHead(nn.Module):
    def __init__(self, hidden: int, seq_len: int, out: int):
        super().__init__()
        self.inp = nn.Linear(N_FEATURES, hidden)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, hidden))
        layer = nn.TransformerEncoderLayer(
            hidden,
            nhead=4 if hidden % 4 == 0 else 1,
            dim_feedforward=2 * hidden,
            dropout=0.0,
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(hidden, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
        return self.head(h[:, -1])


class MobilityPredictor:
    """Predict future vehicle positions from recent ``[x, y, vx, vy]`` history.

    Parameters
    ----------
    kind:
        ``"gru"``, ``"lstm"``, ``"transformer"`` or ``"cv"`` (constant velocity;
        ``"none"`` is a legacy alias).
    history:
        Number of past observations fed to the model.
    hidden:
        Hidden size of the network.
    seed:
        Seed for weight initialisation and mini-batch shuffling.
    train_horizon:
        Number of future steps predicted directly by the network.
    area_size:
        Map side length used to normalise positions; inferred from the
        training trajectories when ``None``.
    """

    def __init__(
        self,
        kind: str = "gru",
        history: int = 5,
        hidden: int = 32,
        seed: int = 0,
        train_horizon: int = 10,
        area_size: float | None = None,
    ):
        kind = _ALIASES.get(kind, kind)
        if kind not in KINDS:
            raise ValueError(f"unknown predictor kind {kind!r}; choose from {KINDS}")
        self.kind = kind
        self.history = int(history)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.train_horizon = int(train_horizon)
        self.area_size = area_size
        self.model: nn.Module | None = None
        self.vel_scale = 1.0
        self.res_scale = 1.0
        self.fitted = False

    # ------------------------------------------------------------- helpers
    def _pad(self, hist: np.ndarray) -> np.ndarray:
        hist = np.asarray(hist, dtype=np.float64)
        if hist.ndim == 2:
            hist = hist[None]
        k = self.history
        if hist.shape[1] >= k:
            return hist[:, -k:]
        pad = np.repeat(hist[:, :1], k - hist.shape[1], axis=1)
        return np.concatenate([pad, hist], axis=1)

    @staticmethod
    def _last_step(hist: np.ndarray) -> np.ndarray:
        """Per-step displacement used by the CV model (B, 2)."""
        if hist.shape[1] >= 2:
            disp = hist[:, -1, :2] - hist[:, -2, :2]
            # fall back to velocity (dt = 1) when padding made the displacement zero
            still = np.linalg.norm(disp, axis=1) < 1e-9
            disp[still] = hist[still, -1, 2:4]
            return disp
        return hist[:, -1, 2:4].copy()

    def _cv(self, hist: np.ndarray, horizon: int) -> np.ndarray:
        steps = np.arange(1, horizon + 1)[None, :, None]
        return hist[:, -1, None, :2] + steps * self._last_step(hist)[:, None, :]

    def _features(self, hist: np.ndarray) -> torch.Tensor:
        s = float(self.area_size or 1.0)
        rel = (hist[:, :, :2] - hist[:, -1:, :2]) / (self.vel_scale * self.history)
        feats = np.concatenate([hist[:, :, :2] / s, hist[:, :, 2:4] / self.vel_scale, rel], axis=-1)
        return torch.as_tensor(feats, dtype=torch.float32)

    def _build(self) -> nn.Module:
        out = 2 * self.train_horizon
        if self.kind == "transformer":
            return _TransformerHead(self.hidden, self.history, out)
        return _RNNHead(self.kind, self.hidden, out)

    def _windows(self, traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k, h = self.history, self.train_horizon
        v, t, _ = traj.shape
        starts = np.arange(0, t - k - h + 1)
        if len(starts) == 0:
            raise ValueError(f"trajectories too short: need >= {k + h} steps, got {t}")
        idx = starts[:, None] + np.arange(k + h)[None]
        win = traj[:, idx].reshape(-1, k + h, traj.shape[-1])
        return win[:, :k], win[:, k:, :2]

    # ---------------------------------------------------------------- API
    def fit(self, trajectories: np.ndarray, epochs: int = 20) -> float:
        """Train on all sliding windows of ``trajectories`` ``(V, T, 4)``.

        Returns the final training MSE of the predicted positions in m^2 (per
        coordinate, averaged over the ``train_horizon`` steps).
        """
        traj = np.asarray(trajectories, dtype=np.float64)
        self.train_horizon = max(1, min(self.train_horizon, traj.shape[1] - self.history))
        hist, fut = self._windows(traj)
        if self.area_size is None:
            self.area_size = float(max(np.abs(traj[..., :2]).max(), 1.0))
        self.vel_scale = float(max(np.abs(traj[..., 2:4]).max(), 1e-3))
        cv = self._cv(hist, self.train_horizon)
        if self.kind == "cv":
            self.fitted = True
            return float(((cv - fut) ** 2).mean())

        resid = fut - cv
        self.res_scale = float(max(resid.std(), 1e-3))
        x = self._features(hist)
        y = torch.as_tensor((resid / self.res_scale).reshape(len(resid), -1), dtype=torch.float32)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model = self._build()
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        rng = np.random.default_rng(self.seed)
        n, bs = len(x), 256
        self.model.train()
        for _ in range(int(epochs)):
            perm = torch.as_tensor(rng.permutation(n))
            for i in range(0, n, bs):
                b = perm[i : i + bs]
                loss = nn.functional.mse_loss(self.model(x[b]), y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()
        self.fitted = True
        pred = self.predict(hist, self.train_horizon)
        return float(((pred - fut) ** 2).mean())

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Forecast positions: ``(B, k, 4)`` history -> ``(B, horizon, 2)`` metres."""
        hist = self._pad(history)
        horizon = int(horizon)
        cv = self._cv(hist, horizon)
        if self.kind == "cv" or not self.fitted or self.model is None:
            return cv
        h = self.train_horizon
        with torch.no_grad():
            res = self.model(self._features(hist)).numpy().reshape(len(hist), h, 2) * self.res_scale
        pred = cv[:, : min(h, horizon)] + res[:, :horizon]
        if horizon > h:
            last = pred[:, -1]
            step = pred[:, -1] - (pred[:, -2] if h >= 2 else hist[:, -1, :2])
            extra = last[:, None] + np.arange(1, horizon - h + 1)[None, :, None] * step[:, None]
            pred = np.concatenate([pred, extra], axis=1)
        return pred

    def dwell_steps(
        self, history: np.ndarray, rsu_pos: np.ndarray, rsu_range: float, horizon: int
    ) -> np.ndarray:
        """Predicted number of consecutive future steps inside ``rsu_range`` of the RSU.

        ``rsu_pos`` is either one RSU ``(2,)`` shared by the batch or one RSU per
        sample ``(B, 2)``. Counting stops at the first predicted step outside
        coverage (dwell time); a vehicle that starts outside coverage gets 0.
        """
        hist = self._pad(history)
        pred = self.predict(hist, horizon)
        rsu = np.asarray(rsu_pos, dtype=np.float64).reshape(-1, 2)
        inside = np.linalg.norm(pred - rsu[:, None, :], axis=-1) <= rsu_range  # (B, horizon)
        now_in = np.linalg.norm(hist[:, -1, :2] - rsu, axis=-1) <= rsu_range
        dwell = np.where(inside.all(1), horizon, np.argmin(inside, axis=1))
        return np.where(now_in, dwell, 0).astype(np.int64)


def mobility_stability(dwell_steps: np.ndarray, horizon: int) -> np.ndarray:
    """Map predicted dwell steps to a mobility-stability score in ``[0, 1]``."""
    return np.clip(np.asarray(dwell_steps, dtype=np.float64) / max(int(horizon), 1), 0.0, 1.0)
