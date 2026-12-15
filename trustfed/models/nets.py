"""Compact neural classifiers for on-board (vehicle-side) training.

All models map a batch of multivariate time series ``(B, T, F)`` to class
logits ``(B, C)`` and are deliberately small (< ~50k parameters) so that local
training is cheap on resource-constrained vehicle ECUs and model updates are
small on the V2I uplink.

* ``mlp``         – flattened window, two hidden layers.
* ``cnn``         – 1-D temporal convolutions (cf. TCN-style driver-behaviour models).
* ``lstm``        – single-layer LSTM (Hochreiter & Schmidhuber, 1997), last hidden state.
* ``transformer`` – tiny Transformer encoder (Vaswani et al., 2017), d_model = 32.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Multilayer perceptron on the flattened ``T x F`` window."""

    def __init__(self, num_features: int, seq_len: int, num_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_features * seq_len, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN1D(nn.Module):
    """Two 1-D convolutions over time followed by global average + max pooling."""

    def __init__(self, num_features: int, seq_len: int, num_classes: int, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(2 * channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))  # (B, C, T)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h)


class LSTMNet(nn.Module):
    """Single-layer LSTM; the final hidden state is classified."""

    def __init__(self, num_features: int, seq_len: int, num_classes: int, hidden: int = 48):
        super().__init__()
        self.lstm = nn.LSTM(num_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


class TinyTransformer(nn.Module):
    """Tiny Transformer encoder with learned positional embeddings and mean pooling."""

    def __init__(
        self,
        num_features: int,
        seq_len: int,
        num_classes: int,
        d_model: int = 32,
        nhead: int = 4,
        layers: int = 2,
        ff: int = 64,
    ):
        super().__init__()
        self.inp = nn.Linear(num_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.pos[:, : x.shape[1]]
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


_MODELS = {"mlp": MLP, "cnn": CNN1D, "lstm": LSTMNet, "transformer": TinyTransformer}


def build_model(
    name: str, num_features: int, seq_len: int, num_classes: int, seed: int | None = None
) -> nn.Module:
    """Instantiate a classifier by name.

    Parameters
    ----------
    name : {"mlp", "cnn", "lstm", "transformer"}
    num_features, seq_len, num_classes : input / output dimensions.
    seed : optional seed for deterministic weight initialisation (uses a
        forked torch RNG, so global random state is left untouched).
    """
    key = name.lower()
    if key not in _MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(_MODELS)}")
    if seed is None:
        return _MODELS[key](num_features, seq_len, num_classes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _MODELS[key](num_features, seq_len, num_classes)
