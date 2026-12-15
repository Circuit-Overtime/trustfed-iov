"""Experiment configuration.

Every experiment is described by a single :class:`Config` object that can be
loaded from / saved to YAML. Sub-configs group parameters by subsystem so the
modules only receive what they need.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

#: Allowed values of ``sim.predictor`` (``"none"`` is normalised to ``"off"``).
PREDICTOR_CHOICES = ("gru", "lstm", "transformer", "cv", "off")


@dataclass
class SimConfig:
    """Vehicular network simulation (mobility, channel, energy)."""

    num_vehicles: int = 40
    num_rsus: int = 8
    num_edges: int = 2
    area_size: float = 2000.0  # metres, square map
    block_size: float = 250.0  # Manhattan grid block length (m)
    speed_min: float = 8.0  # m/s
    speed_max: float = 22.0  # m/s
    rsu_range: float = 350.0  # m, RSU coverage radius
    dt: float = 1.0  # s per mobility step
    round_duration: float = 10.0  # s of simulated time per FL round
    # channel
    bandwidth_hz: float = 10e6
    tx_power_dbm: float = 23.0
    noise_dbm: float = -95.0
    path_loss_exp: float = 2.7
    packet_size_bytes: int = 1500
    # Shannon capacity is capped at the highest PHY rate of a 10 MHz IEEE 802.11p /
    # C-V2X channel (64-QAM 3/4 = 27 Mbit/s).
    max_rate_bps: float = 27e6
    # energy
    battery_capacity_j: float = 3000.0  # dedicated OBU/compute battery (J)
    battery_init_min: float = 0.05  # fraction; some vehicles join nearly empty
    battery_init_max: float = 1.0
    cpu_freq_min_ghz: float = 1.0
    cpu_freq_max_ghz: float = 3.0
    min_battery: float = 0.15  # vehicles below this never participate
    # mobility prediction
    # gru | lstm | transformer: learned trajectory predictor;
    # cv: constant-velocity extrapolation (MobilityPredictor(kind="none"));
    # off: no mobility awareness (stability = 1 for every covered vehicle).
    # "none" is accepted as a deprecated alias of "off".
    predictor: str = "gru"
    predictor_history: int = 5

    def __post_init__(self) -> None:
        # YAML 1.1 parses a bare ``off`` as False (and ``none`` may arrive as None)
        kind = "off" if self.predictor in (False, None) else str(self.predictor).lower()
        if kind == "none":
            kind = "off"
        if kind not in PREDICTOR_CHOICES:
            raise ValueError(f"sim.predictor must be one of {PREDICTOR_CHOICES}, got {self.predictor!r}")
        self.predictor = kind


@dataclass
class DataConfig:
    """Synthetic IoV driving-behaviour dataset."""

    num_samples: int = 12000
    seq_len: int = 12
    num_classes: int = 4
    test_frac: float = 0.2
    partition: str = "dirichlet"  # iid | dirichlet
    dirichlet_alpha: float = 0.5
    noise_level: float = 0.6
    root_samples: int = 200  # small clean server-side dataset (trust reference)


@dataclass
class FLConfig:
    """Federated learning algorithm and local training."""

    rounds: int = 30
    algorithm: str = "fedavg"  # fedavg | fedprox | fednova | feddyn | scaffold
    model: str = "mlp"  # mlp | cnn | lstm | transformer
    clients_per_round: float = 0.5  # fraction of eligible vehicles
    local_epochs: int = 1
    batch_size: int = 32
    lr: float = 0.05
    momentum: float = 0.0
    prox_mu: float = 0.01  # FedProx
    dyn_alpha: float = 0.01  # FedDyn
    edge_rounds: int = 1  # edge aggregations per cloud round
    hierarchical: bool = True
    target_accuracy: float = 0.80  # used for "convergence rounds"


@dataclass
class SecurityConfig:
    """Trust, energy-aware selection, robust aggregation and attacks."""

    selection: str = "trust_energy"  # random | trust | energy | trust_energy
    aggregation: str = "trust_weighted"  # fedavg | median | trimmed_mean | krum | trust_weighted
    alpha: float = 0.5  # weight of trust     in w_i = a*T + b*E + g*D
    beta: float = 0.2  # weight of energy
    gamma: float = 0.3  # weight of data quality
    trust_threshold: float = 0.35
    trust_ema: float = 0.6
    trust_weights: dict[str, float] = field(
        default_factory=lambda: {
            "forwarding": 0.15,
            "model_quality": 0.40,
            "reliability": 0.15,
            "mobility": 0.15,
            "participation": 0.15,
        }
    )
    trim_ratio: float = 0.2
    # adversaries
    attack: str = "none"  # none | label_flip | gaussian | sign_flip | scaling | free_rider
    malicious_frac: float = 0.0
    attack_scale: float = 5.0
    selfish_forwarding: float = 0.3  # forwarding ratio of malicious vehicles


@dataclass
class PrivacyConfig:
    dp: bool = False
    dp_clip: float = 1.0
    dp_noise: float = 0.3  # noise multiplier sigma
    dp_delta: float = 1e-5
    secure_agg: bool = False
    shamir_threshold: float = 0.6  # fraction of group needed to recover a dropped mask


@dataclass
class CompressionConfig:
    method: str = "none"  # none | topk | quant | topk_quant
    topk_ratio: float = 0.1
    quant_bits: int = 8
    error_feedback: bool = True
    adaptive_freq: bool = False
    adaptive_threshold: float = 0.5


@dataclass
class Config:
    name: str = "default"
    seed: int = 42
    device: str = "cpu"
    output_dir: str = "results"
    sim: SimConfig = field(default_factory=SimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    fl: FLConfig = field(default_factory=FLConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Config:
        d = dict(d or {})
        sub = {
            "sim": SimConfig,
            "data": DataConfig,
            "fl": FLConfig,
            "security": SecurityConfig,
            "privacy": PrivacyConfig,
            "compression": CompressionConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, value in d.items():
            if key in sub:
                kwargs[key] = _build(sub[key], value or {})
            elif key in {f.name for f in dataclasses.fields(cls)}:
                kwargs[key] = value
            else:
                raise KeyError(f"unknown config key: {key}")
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Load a YAML config, resolving ``base:`` includes (see :func:`load_config_dict`)."""
        return cls.from_dict(load_config_dict(path))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def override(self, dotted: dict[str, Any]) -> Config:
        """Return a copy with ``{"fl.rounds": 5, ...}`` style overrides applied."""
        d = self.to_dict()
        for key, value in dotted.items():
            node = d
            parts = key.split(".")
            for p in parts[:-1]:
                node = node[p]
            if parts[-1] not in node:
                raise KeyError(f"unknown config key: {key}")
            node[parts[-1]] = value
        return Config.from_dict(d)


def deep_merge(a: dict, b: dict) -> dict:
    """Recursively merge ``b`` into a copy of ``a`` (values of ``b`` win)."""
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config_dict(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML config as a dict, resolving an optional ``base: other.yaml``.

    ``base`` is a path relative to the including file; the including file is
    deep-merged on top of its base, and bases may themselves have a base.
    """
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"circular config base: {' -> '.join(map(str, (*_seen, path)))}")
    with open(path) as fh:
        d = yaml.safe_load(fh) or {}
    base = d.pop("base", None)
    if base:
        d = deep_merge(load_config_dict(path.parent / base, (*_seen, path)), d)
    return d


def _build(klass, values: dict[str, Any]):
    names = {f.name for f in dataclasses.fields(klass)}
    unknown = set(values) - names
    if unknown:
        raise KeyError(f"unknown {klass.__name__} keys: {sorted(unknown)}")
    return klass(**values)
