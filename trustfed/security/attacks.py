"""Adversary models for poisoning and free-riding vehicles.

* ``label_flip`` - data poisoning, :math:`y \\to C - 1 - y` (Tolpegin et al., ESORICS 2020).
* ``gaussian`` - Byzantine update replaced by :math:`\\mathcal N(0, (s\\,\\sigma_\\Delta)^2)`
  (Blanchard et al., 2017).
* ``sign_flip`` - :math:`-s\\,\\Delta` (Damaskinos et al., 2018).
* ``scaling`` - model replacement :math:`s\\,\\Delta` (Bagdasaryan et al., AISTATS 2020).
* ``free_rider`` - no local training, uploads tiny random noise and claims a
  large dataset to obtain a high aggregation weight (Lin et al., 2019).

Here :math:`s` is ``SecurityConfig.attack_scale``.
"""

from __future__ import annotations

import numpy as np
import torch

ATTACKS = ("none", "label_flip", "gaussian", "sign_flip", "scaling", "free_rider")


def _noise(rng: np.random.Generator, shape, std: float, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(rng.normal(0.0, std, size=shape), dtype=like.dtype)


class Attack:
    """A (possibly benign) client behaviour.

    Attributes
    ----------
    name:
        Attack identifier.
    is_free_rider:
        If true the orchestrator should skip local training and call
        :meth:`poison_update` on a zero (or stale) delta.
    """

    def __init__(
        self,
        name: str,
        num_classes: int,
        scale: float,
        free_rider_noise: float = 1e-4,
        claim_factor: float = 5.0,
    ) -> None:
        if name not in ATTACKS:
            raise ValueError(f"unknown attack: {name}")
        self.name = name
        self.num_classes = int(num_classes)
        self.scale = float(scale)
        self.free_rider_noise = float(free_rider_noise)
        self.claim_factor = float(claim_factor)

    @property
    def is_free_rider(self) -> bool:
        return self.name == "free_rider"

    def poison_data(
        self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (possibly poisoned) copies of the local training data."""
        if self.name == "label_flip":
            return X, (self.num_classes - 1 - np.asarray(y)).astype(np.asarray(y).dtype)
        return X, y

    def poison_update(self, delta: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """Transform an honest update into the adversarial one."""
        if self.name == "gaussian":
            std = float(delta.float().std()) if delta.numel() > 1 else 1.0
            std = std if std > 0 else 1e-2
            return _noise(rng, delta.shape, self.scale * std, delta)
        if self.name == "sign_flip":
            return -self.scale * delta
        if self.name == "scaling":
            return self.scale * delta
        if self.name == "free_rider":
            return _noise(rng, delta.shape, self.free_rider_noise, delta)
        return delta

    def claimed_samples(self, num_samples: int) -> int:
        """Dataset size reported to the server (inflated by free riders)."""
        return int(num_samples * self.claim_factor) if self.is_free_rider else int(num_samples)

    def __repr__(self) -> str:
        return f"Attack(name={self.name!r}, scale={self.scale})"


def get_attack(name: str, num_classes: int, scale: float) -> Attack:
    """Factory for :class:`Attack`."""
    return Attack(name, num_classes, scale)
