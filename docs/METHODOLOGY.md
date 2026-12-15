# Methodology

This document defines precisely what TrustFed-IoV simulates, what each metric measures and which assumptions the reported results rest on. Every section refers to the module that implements it.

## 1. System model

**Topology.** `V` vehicles drive on a Manhattan street grid (`sim/mobility.py`). `R` road-side units (RSUs) sit at grid intersections and are clustered into `E` edge-server regions. A vehicle is *covered* when it is within `rsu_range` of an RSU. Only covered vehicles can take part in a round.

**Round structure.** One global (cloud) round lasts `round_duration` seconds of simulated time and consists of:

1. mobility update and vehicle states (position, velocity, RSU, battery, CPU frequency, SNR);
2. trust, energy and mobility-stability scores for every vehicle;
3. client selection among eligible vehicles: alive, covered and with battery ≥ `min_battery`;
4. global-model download, local training, optional DP and compression, upload;
5. per-edge scoring, trust update and aggregation (optionally with secure aggregation);
6. cloud aggregation with the FL algorithm's server rule, then evaluation.

With `fl.edge_rounds > 1`, steps 4–5 repeat within a region before the cloud aggregates.

**Channel and transfers** (`sim/channel.py`, `sim/network.py`). The model is log-distance path loss with log-normal shadowing, an SNR-dependent packet success probability and Shannon capacity capped at a realistic V2X rate. A model transfer is split into packets with bounded ARQ retransmissions. It fails if a packet exhausts its retries, if the vehicle is outside coverage at the start or end of the transfer, or if its battery runs out.

**Energy** (`sim/energy.py`). Training energy follows the CMOS dynamic-power model `κ · cycles · f²` with training time `cycles / f`. Radio energy is transmit power times airtime, and each vehicle also has a baseline draw. A vehicle with an empty battery is dead for the rest of the run.

**Data** (`data/iov_dataset.py`). The dataset is synthetic multivariate driving telemetry: windows of 12 steps × 8 signals labelled normal, aggressive, drowsy or distracted. It is partitioned over vehicles with a Dirichlet(α) label skew (Hsu et al., 2019). The cloud holds a small clean *root dataset*, disjoint from the test set and drawn from the training split before partitioning, which is used only to compute the trust reference update (FLTrust, Cao et al., 2021).

## 2. Threat model

- A fraction `malicious_frac` of vehicles is controlled by the adversary. They do not follow the protocol: they skip DP clipping, and they may poison data or updates and misreport sample counts.
- Malicious vehicles also behave selfishly in V2V relaying, forwarding only `selfish_forwarding` of the packets they are asked to relay.
- Attacks (`security/attacks.py`):

  | Attack | What the malicious vehicle sends |
  |---|---|
  | `label_flip` | an update trained on `y → C−1−y` |
  | `gaussian` | random noise scaled to the update's statistics |
  | `sign_flip` | `−s·Δ` |
  | `scaling` | `s·Δ` |
  | `free_rider` | no training; near-zero noise, claiming 5× its samples |

- RSUs, edge servers and the cloud are honest-but-curious. They follow the protocol but may try to learn individual updates, which is what secure aggregation and DP protect against.
- The adversary does not know the root dataset.

## 3. Trust, energy and selection

**Trust** (`security/trust.py`). For vehicle *i*, the raw trust is a weighted sum of five factors in [0, 1]:

| Factor | Source |
|---|---|
| forwarding | beta-reputation of V2V packets relayed / asked to relay |
| model quality | ReLU(cos(Δᵢ, Δ_ref)) × magnitude consistency, normalised by the cohort median and smoothed over rounds |
| reliability | beta-reputation of successful uploads |
| mobility | predicted fraction of the next horizon spent in RSU coverage (GRU/LSTM/Transformer or constant velocity) |
| participation | selection count relative to the fleet-wide selection rate |

Raw trust is multiplied by `min(1, q_i / q_crit)`, so good networking cannot make up for adversarial updates. It is then smoothed with an asymmetric EMA: trust falls with memory `ema²` and rises with memory `ema`. Vehicles that are not observed in a round drift slowly back to the prior (forgiveness), unless their accumulated model-quality evidence is below `q_crit`.

**Energy score** (`security/energy_aware.py`). A weighted combination of battery level, CPU frequency, mobility stability and channel SNR.

**Selection** (`security/selection.py`). Vehicles with trust below `trust_threshold` are excluded. The remaining `k = ⌈clients_per_round · |eligible|⌉` vehicles are sampled without replacement with probability proportional to softmax(score/temperature), with an ε-greedy exploration share. For `trust_energy` the score is `(αT + βE + 0.2·S)/(α + β + 0.2)`, where S is mobility stability.

## 4. Aggregation

**Edge level** (`core/hierarchy.py`). The weight of an accepted update is `wᵢ ∝ αTᵢ + βEᵢ + γDᵢ`, where Dᵢ is data quality from sample count and label entropy. Vehicles below the trust threshold, or whose update points away from the root reference (quality 0), get weight 0. Each update is first clipped to the median update norm of the cohort. Baselines: sample-weighted FedAvg, coordinate median, trimmed mean and Multi-Krum.

**Cloud level.** Each edge sends one regional update. The cloud applies the FL algorithm's server rule, using statistics computed over *accepted* updates only:

- **FedAvg / FedProx:** sample-weighted average of the regional updates.
- **FedNova:** updates are normalised by their effective local steps `aᵢ` before the regional sum, which makes the hierarchical rule equal to the flat rule under sample weights.
- **FedDyn:** `h ← h − α/N · Σ_{i∈P} Δᵢ`.
- **SCAFFOLD:** `c ← c + 1/N · Σ_{i∈S} Δcᵢ`.

Client-side algorithm state is committed only when the server accepts the update.

**Approximation.** With trust weighting, the hierarchical weight of a client is `(n_e/N) · wᵢ / Σ_{j∈e} wⱼ` rather than `wᵢ / Σ wⱼ`. The two are identical for sample weights.

## 5. Privacy

**Secure aggregation** (`security/privacy.py`, `core/hierarchy.py`). Pairwise additive masks are used (Bonawitz et al., 2017). Pairwise seeds come from a key agreement, and secret keys are Shamir-shared so that the masks of dropped vehicles can be removed. The edge needs per-vehicle trust and norms but must not see individual updates, so the protocol has two phases:

1. Each vehicle uploads a 128-dimensional public random projection (Johnson–Lindenstrauss sketch) of its update. Quality and norms are computed from the sketches.
2. The edge returns `(wᵢ, sᵢ)`, and each vehicle uploads `mask(wᵢ·sᵢ·Δᵢ)`.

Every released group sum has at least 3 surviving members. Vehicles are assumed to sketch the same update they mask; enforcing this with commitments or zero-knowledge proofs is out of scope. Simulation simplifications: masks are real-valued, not finite-field, and SCAFFOLD control variates are sent in plaintext, so SCAFFOLD is not covered by the privacy guarantees.

**Differential privacy** (Gaussian mechanism, DP-FedAvg style). Every honest vehicle clips its update to L2 norm `C` and adds Gaussian noise:

- **With secure aggregation:** noise std `σC/√3`. Trust weights become a binary gate, so every sum the edge can observe has sensitivity `C` and noise std ≥ `σC`.
- **Without secure aggregation:** noise std `σC` (local DP). Every individual update is protected, so robust rules that inspect updates are post-processing.

Accounting uses the Rényi DP of the Gaussian mechanism with sampling rate `q = 1`. No privacy amplification by subsampling is claimed, because trust-based selection is not uniform sampling. There is one composition step per edge round, and the RDP-to-(ε, δ) conversion follows Canonne et al. (2020). The reported ε is therefore a per-vehicle worst case: it assumes the vehicle takes part in every round.

**Empirical leakage.** A loss-threshold membership-inference attack (Yeom et al., 2018) is run on the final model. Members are training samples of honest vehicles that trained at least once; non-members are test samples. The reported value is the ROC-AUC, where 0.5 means no measurable leakage.

## 6. Metrics

| Metric | Definition |
|---|---|
| Accuracy, precision, recall, F1 | test-set metrics of the global model, macro-averaged over the 4 classes |
| Accuracy (last 5) | mean test accuracy over the last 5 global rounds (the headline number; single rounds fluctuate) |
| Convergence round | first round with test accuracy ≥ `fl.target_accuracy` (0.80) |
| Poisoning success rate | label flip: fraction of test samples classified as the attacker's flipped label; untargeted attacks: relative accuracy drop vs. the clean run with the same defence, `1 − resilience` |
| Attack resilience | last-5 accuracy under attack ÷ last-5 accuracy of the clean run with the same defence (clipped to [0, 1]) |
| Detection precision / recall | malicious vehicles flagged by final trust < `trust_threshold` |
| Upload / download cost | application payload bytes offered to the vehicle–RSU link, including SCAFFOLD control variates and secure-aggregation sketches |
| Communication overhead | (upload + download) ÷ (dense 32-bit model size × rounds) |
| Energy consumption | total battery energy drawn by all vehicles: training, radio and baseline |
| Network lifetime | a vehicle is *operational* while it is alive and its battery is ≥ `min_battery` (below that it can no longer train). Lifetime = first round with fewer than 50 % of the initially operational vehicles left (HND); also reported: first vehicle lost (FND), operational vehicles at the end, and physical battery depletion |
| Detection metrics | undefined (empty) in runs without attackers |
| Latency | per-round completion time: max over accepted vehicles of download + local training + upload time |
| Packet delivery ratio | delivered / sent packets; reported for V2I model traffic (`v2i_pdr`) and V2I + V2V relaying combined (`pdr`) |
| Throughput | delivered V2I bits per second of simulated round time |
| ε | (ε, δ)-DP budget after all rounds, δ = `privacy.dp_delta` |

## 7. Reproducibility

All randomness flows from `cfg.seed` through explicit generators, and two runs with the same seed and package versions produce identical metric files. The published tables are means ± standard deviations over several seeds (`--seeds`). The versions used are listed in `requirements-lock.txt` and recorded in each results folder's `environment.json`.

## 8. Limitations

- The dataset and the network are simulated. The results support relative comparisons between methods, not absolute performance claims for a real deployment.
- During local training, positions are extrapolated in a straight line to decide whether the upload is still in coverage.
- Meaningful formal DP guarantees (single-digit ε) need many more participants per round than the 40-vehicle scenario. The privacy experiments quantify the utility cost of DP at the noise levels that the scenario can tolerate.
- Sketch consistency under secure aggregation is assumed, not enforced.
