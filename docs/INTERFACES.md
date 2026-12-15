# TrustFed-IoV — module interfaces

> This is the original design contract the subsystems were built against. The
> implemented API has grown since (extra optional arguments, `cv`/`off` mobility
> predictors, secure-aggregation details); the module docstrings and
> [`METHODOLOGY.md`](METHODOLOGY.md) describe the current behaviour.

This is the contract between subsystems. Shared types live in
`trustfed/types.py`, configuration in `trustfed/config.py`, helpers in
`trustfed/utils.py`. **Do not change those three files**; if you need something
extra, put it in your own module.

Conventions
- Model parameters/updates travel as flat 1-D `torch.float32` tensors
  (`utils.get_flat_params` / `utils.set_flat_params`).
- Randomness: every class takes a `np.random.Generator` (`rng`) or seed; never
  use global random state, so runs are reproducible.
- Data tensors have shape `(N, T, F)` = (samples, seq_len, features), labels `(N,)` int64.
- Python 3.10+, type hints, numpy-style docstrings, no prints (use `utils.get_logger`).
- CPU only; everything must run fast (CI runs a 3-round smoke experiment in < 1 min).

---------------------------------------------------------------------------
## 1. `trustfed/sim/` — vehicular network simulation (owner: agent SIM)

```python
# sim/mobility.py
class MobilityModel:
    def __init__(self, cfg: SimConfig, rng: np.random.Generator): ...
    rsu_pos: np.ndarray        # (R, 2) RSU coordinates (placed at grid intersections)
    rsu_to_edge: np.ndarray    # (R,) int edge-server id of every RSU (spatial clustering)
    def step(self, n_steps: int = 1) -> None          # advance by n_steps * cfg.dt
    def positions(self) -> np.ndarray                  # (V, 2)
    def velocities(self) -> np.ndarray                 # (V, 2)
    def nearest_rsu(self, pos: np.ndarray) -> tuple[int, float]   # (-1, dist) if out of range
    def history(self, vid: int, k: int) -> np.ndarray  # (k, 4) last k [x, y, vx, vy], padded
    def trajectories(self) -> np.ndarray                # (V, T, 4) full recorded history

# sim/channel.py
class ChannelModel:
    def __init__(self, cfg: SimConfig, rng): ...
    def snr_db(self, dist) -> float | np.ndarray        # log-distance path loss + shadowing
    def data_rate(self, dist) -> float | np.ndarray     # Shannon capacity, bit/s
    def packet_success_prob(self, dist) -> float | np.ndarray

# sim/energy.py
class EnergyModel:
    def __init__(self, cfg: SimConfig, num_vehicles: int, rng): ...
    cpu_freq: np.ndarray       # (V,) GHz
    def train_energy(self, vid, num_samples, epochs, model_params) -> float  # J (kappa * cycles * f^2)
    def tx_energy(self, vid, nbytes, data_rate) -> float                     # J
    def consume(self, vid, joules) -> None
    def battery(self, vid) -> float                     # fraction [0, 1]
    def batteries(self) -> np.ndarray                   # (V,)
    def alive(self) -> np.ndarray                       # (V,) bool, battery > 0
    def total_consumed(self) -> float

# sim/network.py
class NetworkSimulator:
    def __init__(self, cfg: SimConfig, rng): ...       # builds mobility, channel, energy
    mobility: MobilityModel; channel: ChannelModel; energy: EnergyModel
    num_vehicles: int; num_rsus: int; num_edges: int
    def set_misbehaving(self, vids: Iterable[int], forwarding_ratio: float) -> None
    def advance(self, seconds: float) -> None          # moves vehicles + simulates V2V relaying
    def vehicle_states(self) -> list[VehicleState]
    def transmit(self, vid: int, nbytes: int, direction: str = "up") -> TxResult
        # packetised transfer over the vehicle<->RSU link; fails if vehicle out of
        # coverage or leaves coverage before the transfer completes; charges tx energy
    def forwarding_ratio(self, vid: int) -> float      # packets relayed / packets asked to relay
    def reliability(self, vid: int) -> float           # successful transmissions / attempts (history)
    def stats(self) -> dict                             # pdr, avg_latency_s, throughput_bps,
                                                        # bytes_up, bytes_down, energy_j, alive
    def reset_round_stats(self) -> None                 # per-round counters

# sim/predictor.py — mobility-aware FL
class MobilityPredictor:
    def __init__(self, kind: str = "gru", history: int = 5, hidden: int = 32, seed: int = 0): ...
    def fit(self, trajectories: np.ndarray, epochs: int = 20) -> float      # returns final MSE
    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray     # (B,k,4) -> (B,horizon,2)
    def dwell_steps(self, history, rsu_pos, rsu_range, horizon) -> np.ndarray  # (B,) predicted steps in coverage
def mobility_stability(dwell_steps: np.ndarray, horizon: int) -> np.ndarray  # -> [0,1]
```

---------------------------------------------------------------------------
## 2. `trustfed/data/`, `trustfed/models/`, `trustfed/fl/` (owner: agent FL)

```python
# data/iov_dataset.py
FEATURE_NAMES: list[str]   # speed, accel, brake, steering, jerk, rpm, lane_offset, headway
CLASS_NAMES: list[str]     # normal, aggressive, drowsy, distracted
def make_iov_dataset(cfg: DataConfig, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # X_train (N,T,F) float32 standardised, y_train int64, X_test, y_test

# data/partition.py
def partition(y: np.ndarray, num_clients: int, method: str, alpha: float,
              rng: np.random.Generator, min_size: int = 10) -> list[np.ndarray]   # index arrays
def label_entropy(y: np.ndarray, num_classes: int) -> float    # normalised [0,1]
def data_quality(y: np.ndarray, num_classes: int, max_samples: int) -> float  # [0,1] size*balance score D_i

# models/nets.py
def build_model(name: str, num_features: int, seq_len: int, num_classes: int) -> nn.Module
    # name in {"mlp", "cnn", "lstm", "transformer"}; input (B,T,F) -> logits (B,C); keep each < ~50k params
# models/xgb.py
class XGBoostBaseline:   # centralised and "federated bagging" (avg of per-client probs) baselines
    def fit(self, X, y) -> self; def predict(self, X) -> np.ndarray; def predict_proba(self, X)
def federated_xgb_bagging(client_data: list[tuple[X, y]], X_test, **kw) -> np.ndarray  # predictions

# fl/client.py
class LocalTrainer:
    def __init__(self, cfg: FLConfig, device: str = "cpu"): ...
    def train(self, model: nn.Module, global_vec: torch.Tensor, X: np.ndarray, y: np.ndarray,
              client_state: dict, server_state: dict, rng: np.random.Generator) -> ClientUpdate
        # loads global_vec into model, trains local_epochs with algorithm-specific objective:
        # fedavg/fednova: plain SGD; fedprox: + mu/2||w-w_g||^2; feddyn: dynamic regulariser using
        # client_state["h"]; scaffold: gradient correction (c - c_i), updates client_state["c"]
        # and puts the control delta in ClientUpdate.extra["c_delta"].
        # Returns delta = w_local - w_global, num_steps = tau.
        # vid=-1 (caller sets it).

# fl/algorithms.py
class ServerAlgorithm:
    name: str
    state: dict                                   # e.g. {"c": tensor} for SCAFFOLD, passed as server_state
    def aggregate(self, global_vec: torch.Tensor, updates: list[ClientUpdate],
                  weights: np.ndarray | None = None) -> torch.Tensor   # new global vector
        # weights None -> proportional to num_samples; otherwise normalised weights (trust weighting)
def get_algorithm(name: str, cfg: FLConfig, dim: int) -> ServerAlgorithm
    # fedavg, fedprox, fednova (tau-normalised), feddyn (server h state), scaffold (server c)

# fl/evaluate.py
def evaluate(model: nn.Module, X, y, num_classes: int, batch_size: int = 512) -> dict
    # {"accuracy","precision","recall","f1" (macro),"loss","confusion" (list of lists)}
def predict(model, X, batch_size=512) -> np.ndarray
def per_sample_loss(model, X, y) -> np.ndarray    # used by membership-inference privacy metric
```

---------------------------------------------------------------------------
## 3. `trustfed/security/` (owner: agent SEC)

```python
# security/trust.py
class TrustEvaluator:
    def __init__(self, num_vehicles: int, weights: dict[str, float], ema: float = 0.6, init: float = 0.5): ...
    def update(self, vid: int, *, forwarding: float, model_quality: float, reliability: float,
               mobility: float, participation: float) -> float     # each factor in [0,1]
    def score(self, vid) -> float; def scores(self) -> np.ndarray; def factors(self, vid) -> dict
    def penalise(self, vid, amount: float) -> None                 # e.g. dropped upload
def model_quality(deltas: torch.Tensor, reference: torch.Tensor) -> np.ndarray
    # deltas (n,d) vs server reference delta (d,) from the root dataset (FLTrust-style):
    # ReLU(cosine) * magnitude-consistency, in [0,1]
def participation_ratio(selected_counts, rounds_elapsed) -> np.ndarray

# security/energy_aware.py
def energy_score(battery, cpu_freq, mobility, snr_db, cpu_max=3.0, snr_ref=30.0,
                 weights=(0.4, 0.2, 0.2, 0.2)) -> np.ndarray      # f(battery, CPU, mobility, channel) in [0,1]
def eligible(battery, min_battery) -> np.ndarray                   # bool mask

# security/selection.py
class ClientSelector:
    def __init__(self, cfg: SecurityConfig, rng): ...
    def select(self, candidates: np.ndarray, k: int, trust: np.ndarray, energy: np.ndarray,
               stability: np.ndarray) -> np.ndarray
        # strategies: random | trust | energy | trust_energy. Vehicles with trust below
        # cfg.trust_threshold are excluded (except random). Use a little exploration
        # (epsilon-greedy / softmax sampling) so new vehicles get a chance.

# security/aggregation.py
def trust_weights(trust, energy, quality, alpha, beta, gamma) -> np.ndarray   # w_i = aT+bE+gD, normalised
def coordinate_median(deltas: torch.Tensor) -> torch.Tensor
def trimmed_mean(deltas, ratio) -> torch.Tensor
def krum(deltas, num_byzantine, multi: int = 1) -> tuple[torch.Tensor, np.ndarray]   # agg, chosen idx
def robust_aggregate(method: str, deltas: torch.Tensor, num_samples: np.ndarray,
                     weights: np.ndarray | None, cfg: SecurityConfig) -> tuple[torch.Tensor, np.ndarray]
    # returns aggregated delta and the effective per-client weights used

# security/attacks.py
class Attack:  name; def poison_data(self, X, y, rng) -> (X, y); def poison_update(self, delta, rng) -> delta
               is_free_rider: bool
def get_attack(name: str, num_classes: int, scale: float) -> Attack
    # none, label_flip (y -> C-1-y), gaussian (replace with N(0, scale*std)), sign_flip (-scale*delta),
    # scaling (scale*delta, model replacement), free_rider (no training; sends small random noise
    # or stale update and claims many samples)

# security/privacy.py
def clip_and_noise(delta, clip, noise_multiplier, generator: torch.Generator) -> torch.Tensor
class RDPAccountant:  def __init__(self, noise_multiplier, sample_rate); def step(self, n=1); def epsilon(self, delta) -> float
def shamir_split(secret: int, n: int, t: int, prime: int = 2**61 - 1, rng=None) -> list[tuple[int,int]]
def shamir_reconstruct(shares: list[tuple[int,int]], prime: int = 2**61 - 1) -> int
class SecureAggregator:
    # pairwise additive masking (Bonawitz et al.) with seeds shared via Shamir so that
    # masks of dropped clients can be removed. Masked vectors reveal nothing individually,
    # the sum of masked vectors equals the sum of true vectors.
    def __init__(self, client_ids: list[int], dim: int, threshold: int, seed: int): ...
    def mask(self, vid: int, vec: torch.Tensor) -> torch.Tensor
    def unmask_sum(self, masked: dict[int, torch.Tensor], dropped: list[int]) -> torch.Tensor
    # NOTE secure aggregation only returns the SUM, so callers pre-scale vec by its weight.

# security/compression.py
class Compressor:
    def __init__(self, cfg: CompressionConfig): ...
    def compress(self, vid: int, delta: torch.Tensor) -> tuple[dict, int]   # payload, bytes on the wire
    def decompress(self, payload: dict) -> torch.Tensor
        # none: 32 bit dense; topk: values (32b) + indices (32b), error feedback residual per vid;
        # quant: stochastic uniform b-bit + per-tensor scale; topk_quant: both
class AdaptiveFrequency:
    def __init__(self, threshold: float): ...
    def should_send(self, vid: int, delta: torch.Tensor, snr_db: float) -> bool
        # skip communication when the update changed little since the last sent one
        # (relative norm change < threshold) and the channel is poor
```

---------------------------------------------------------------------------
## 4. `trustfed/core/`, `trustfed/eval/`, `trustfed/cli.py` (owner: agent CORE)

```python
# eval/metrics.py
def convergence_round(acc_curve: list[float], target: float) -> int | None
def attack_success_rate(model, X_test, y_test, attack_name, num_classes) -> float
    # label_flip: fraction of test samples predicted as the flipped label; others: 1 - acc/clean ref handled by caller
def attack_resilience(acc_attacked: float, acc_clean: float) -> float
def membership_inference_auc(model, X_members, y_members, X_non, y_non) -> float   # privacy leakage
def network_lifetime(alive_curve: list[int], total: int, frac: float = 0.5) -> int | None  # first round alive < frac

# core/hierarchy.py
class RSUNode / EdgeServer / CloudServer — hierarchical aggregation
    vehicles -> RSU (relay + optional secure aggregation per RSU group)
    -> edge server (trust-weighted/robust aggregation of its region, edge_rounds times)
    -> cloud (sample-weighted aggregation of edge models into the global model)

# core/runner.py
class Experiment:
    def __init__(self, cfg: Config): ...
    def run(self, progress: bool = False) -> "History"
class History:  rounds: list[RoundMetrics]; summary: dict; def save(self, out_dir); def to_frame_dict(self)

# cli.py  (entry point `trustfed`)
trustfed run --config configs/x.yaml [--set fl.rounds=5 ...] [--out results/]
trustfed compare --configs a.yaml b.yaml ... --out results/compare
trustfed plot --results results/compare
```

Round pipeline (matches the system architecture in the notes):

1. vehicle layer → `NetworkSimulator.advance` + `vehicle_states`
2. trust evaluation module → `TrustEvaluator`
3. energy estimation → `energy_score`
4. client selection → `ClientSelector.select` (uses mobility prediction → stability)
5. download global model → local training (`LocalTrainer`) → attack hooks → DP → compression
6. upload via `NetworkSimulator.transmit` (may fail: mobility / channel)
7. secure aggregation at RSU group → edge server aggregation (trust weighted `w_i = aT_i + bE_i + gD_i`)
8. global aggregation at cloud (`ServerAlgorithm.aggregate`) → evaluate → metrics
