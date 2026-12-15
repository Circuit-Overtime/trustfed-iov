"""Shared data structures passed between subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class VehicleState:
    """Snapshot of one vehicle as seen by the network layer."""

    vid: int
    pos: np.ndarray  # (2,) metres
    vel: np.ndarray  # (2,) m/s
    rsu_id: int  # -1 when out of coverage
    edge_id: int  # -1 when out of coverage
    battery: float  # [0, 1]
    cpu_freq: float  # GHz
    snr_db: float
    data_rate: float  # bit/s on the uplink to its RSU (0 if uncovered)
    alive: bool = True


@dataclass
class TxResult:
    """Outcome of a single model transfer between a vehicle and its RSU."""

    success: bool
    latency_s: float
    energy_j: float
    packets_sent: int
    packets_delivered: int
    nbytes: int


@dataclass
class ClientUpdate:
    """What a vehicle sends upstream after local training.

    ``delta`` is the flat parameter difference ``local - global`` (1-D float32).
    """

    vid: int
    delta: torch.Tensor
    num_samples: int
    train_loss: float
    num_steps: int  # local SGD steps (tau, used by FedNova)
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. SCAFFOLD control delta
    upload_bytes: int = 0
    malicious: bool = False  # ground truth, only used for evaluation


@dataclass
class RoundMetrics:
    """Everything recorded for one global (cloud) round."""

    round: int
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    loss: float = 0.0
    num_selected: int = 0
    num_received: int = 0
    num_malicious_selected: int = 0
    num_malicious_received: int = 0
    upload_bytes: int = 0
    download_bytes: int = 0
    latency_s: float = 0.0
    pdr: float = 0.0
    throughput_bps: float = 0.0
    energy_j: float = 0.0
    alive_vehicles: int = 0
    mean_trust_honest: float = 0.0
    mean_trust_malicious: float = 0.0
    attack_success_rate: float = 0.0
    epsilon: float = 0.0
    wall_time_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
