"""Small helpers shared across the package."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> np.random.Generator:
    """Seed python, numpy and torch; return a numpy Generator for local use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    """Concatenate all trainable parameters into one detached 1-D tensor."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()


def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    """Write a flat vector produced by :func:`get_flat_params` back into ``model``."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p))
            offset += n
    if offset != flat.numel():
        raise ValueError(f"flat vector has {flat.numel()} values, model needs {offset}")


def get_flat_grads(model: nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
            for p in model.parameters()
        ]
    )


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def tensor_bytes(numel: int, bits: int = 32) -> int:
    return int(np.ceil(numel * bits / 8))


def get_logger(name: str = "trustfed") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger
