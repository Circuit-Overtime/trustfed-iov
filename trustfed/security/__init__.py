"""Security, trust, privacy and communication-efficiency components of TrustFed-IoV."""

from trustfed.security.aggregation import (
    clip_to_median_norm,
    coordinate_median,
    krum,
    robust_aggregate,
    trimmed_mean,
    trust_weights,
)
from trustfed.security.attacks import ATTACKS, Attack, get_attack
from trustfed.security.compression import AdaptiveFrequency, Compressor
from trustfed.security.energy_aware import eligible, energy_score
from trustfed.security.privacy import (
    RDPAccountant,
    SecureAggregator,
    clip_and_noise,
    shamir_reconstruct,
    shamir_split,
)
from trustfed.security.selection import ClientSelector
from trustfed.security.trust import TrustEvaluator, model_quality, participation_ratio

__all__ = [
    "ATTACKS",
    "AdaptiveFrequency",
    "Attack",
    "ClientSelector",
    "Compressor",
    "RDPAccountant",
    "SecureAggregator",
    "TrustEvaluator",
    "clip_and_noise",
    "clip_to_median_norm",
    "coordinate_median",
    "eligible",
    "energy_score",
    "get_attack",
    "krum",
    "model_quality",
    "participation_ratio",
    "robust_aggregate",
    "shamir_reconstruct",
    "shamir_split",
    "trimmed_mean",
    "trust_weights",
]
