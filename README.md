# TrustFed-IoV

[![CI](https://github.com/Circuit-Overtime/trustfed-iov/actions/workflows/ci.yml/badge.svg)](https://github.com/Circuit-Overtime/trustfed-iov/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**A secure, trust- and energy-aware hierarchical federated learning framework for the Internet of Vehicles (IoV).**

Connected vehicles continuously generate sensitive data: GPS traces, driving behaviour, camera and LiDAR frames, diagnostics and traffic information. Uploading all of it to a cloud server raises privacy concerns and costs bandwidth and latency. Federated learning (FL) keeps raw data on the vehicle, but existing FL frameworks assume honest participants, stable links, balanced data and a fixed aggregation strategy. Vehicular networks offer none of these. They have to cope with malicious clients, free riders, communication bottlenecks, heterogeneous (non-IID) data, unreliable participants, limited energy and frequent topology changes.

TrustFed-IoV is a simulation framework and reference implementation that addresses these problems together:

| Problem | Mechanism in TrustFed-IoV |
|---|---|
| Malicious clients / model poisoning | Dynamic multi-factor **trust evaluation**, trust-gated selection and **trust-weighted aggregation** `w_i = αT_i + βE_i + γD_i`, with median-norm clipping |
| Free riders | Model-quality scoring against a small root dataset (FLTrust-style) plus magnitude consistency |
| Communication bottleneck | **Top-k sparsification**, **stochastic quantisation** (with error feedback) and **adaptive communication frequency** |
| Frequent topology changes | **Mobility-aware FL**: a GRU / LSTM / Transformer predicts RSU dwell time and feeds selection and trust |
| Energy limits | **Energy-aware participation** `f(battery, CPU, mobility, channel)` and a battery model in the simulator |
| Scale and latency | **Edge-assisted hierarchical FL**: vehicle → RSU → edge server → cloud |
| Privacy | **Differential privacy** (with an RDP accountant), **pairwise-mask secure aggregation** with **Shamir secret sharing** for dropout recovery |

## Architecture

```mermaid
flowchart TB
    subgraph Cloud
        C[Cloud server / global coordinator<br/>FedAvg · FedProx · FedNova · FedDyn · SCAFFOLD]
    end
    subgraph Edge layer
        E1[Edge server 1<br/>trust update · secure + trust-weighted aggregation]
        E2[Edge server 2<br/>trust update · secure + trust-weighted aggregation]
    end
    subgraph RSU layer
        R1[RSUs] --- R2[RSUs]
    end
    subgraph Vehicle layer
        V1[Vehicles<br/>local training · DP · compression]
        V2[Vehicles<br/>local training · DP · compression]
    end
    V1 -->|masked, compressed updates| R1 --> E1 --> C
    V2 -->|masked, compressed updates| R2 --> E2 --> C
    C -.->|global model| E1 & E2
```

Each round follows the pipeline below. Vehicles never share raw data; they send only (masked, compressed, optionally noised) model updates.

```
vehicle layer → trust evaluation → energy estimation → client selection → local training
             → secure aggregation → edge server → global aggregation → cloud
```

1. **Vehicle layer.** The network simulator moves vehicles on a Manhattan grid, models the V2I channel (log-distance path loss, shadowing, Shannon capacity), V2V packet relaying and battery drain.
2. **Trust evaluation.** For each vehicle, trust combines five factors: packet-forwarding history, model quality, communication reliability, mobility stability and historical participation. It uses asymmetric smoothing, so trust is lost faster than it is gained.
3. **Energy estimation.** A participation score is computed from battery level, CPU frequency, mobility and channel quality.
4. **Client selection.** Vehicles are ranked by trust, energy and mobility, with exploration; low-trust vehicles are excluded.
5. **Local training.** Each selected vehicle trains a local MLP, 1D-CNN, LSTM or Transformer under the chosen FL algorithm, then applies DP noise and compression.
6. **Upload.** Updates go through the packet-level simulator. An upload fails if the vehicle leaves RSU coverage or its battery dies.
7. **Edge aggregation.** Each edge server scores updates and updates trust, then runs secure aggregation per RSU group, followed by trust-weighted or robust aggregation.
8. **Cloud aggregation.** The cloud combines the edge models with the algorithm-specific rule and evaluates the result.

With secure aggregation enabled, the edge server cannot see individual updates. Model quality is therefore scored on a public random projection (JL sketch) of each update, and the weights computed from it are applied inside the masked sum. The full protocol, the threat model, the DP guarantee and the exact definition of every metric are in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Features

- **FL algorithms:** FedAvg, FedProx, FedNova, FedDyn, SCAFFOLD
- **Local models:** MLP, 1D-CNN, LSTM, Transformer (PyTorch), plus an XGBoost baseline (centralised and federated bagging)
- **Mobility predictors:** GRU, LSTM, Transformer, constant velocity (`cv`), or no mobility awareness (`off`)
- **Attacks:** label flipping, Gaussian noise, sign flipping, scaling (model replacement), free riding, selfish packet dropping
- **Defences / aggregation rules:** TrustFed trust-weighted aggregation, coordinate median, trimmed mean, (Multi-)Krum, FedAvg
- **Privacy:** differential privacy with per-vehicle clipping and Gaussian noise: local DP, or distributed DP under secure aggregation. A Rényi-DP accountant reports ε. Bonawitz-style secure aggregation with Shamir secret sharing, where every released group sum has at least 3 vehicles
- **Compression:** top-k, b-bit stochastic quantisation, both combined, error feedback, adaptive communication frequency
- **Metrics:**
  - *Learning:* accuracy, precision, recall, F1, convergence rounds
  - *Security:* model-poisoning (attack) success rate, attack resilience, malicious-client detection precision/recall
  - *Privacy:* privacy leakage measured as membership-inference AUC, and the privacy budget ε
  - *Communication:* overhead, upload and download cost
  - *Network:* energy consumption, network lifetime, latency, packet delivery ratio (PDR), throughput

## Installation

```bash
git clone https://github.com/Circuit-Overtime/trustfed-iov.git
cd trustfed-iov
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
```

Python 3.10 or newer. Everything runs on CPU. The default 30-round experiment with 40 vehicles takes a few seconds.

## Quick start

```bash
# a 3-round sanity check (the one CI runs)
trustfed run --config configs/smoke.yaml

# full TrustFed-IoV with default settings, plus figures
trustfed run --config configs/default.yaml --plot

# override any config value from the command line
trustfed run -c configs/default.yaml --set security.attack=sign_flip security.malicious_frac=0.2

# compare several configurations side by side
trustfed compare --configs configs/attack_label_flip_fedavg.yaml configs/attack_label_flip_trustfed.yaml \
                 --out results/label_flip

# reproduce every benchmark table and figure
python experiments/run_benchmarks.py            # all suites
python experiments/run_benchmarks.py --suite attacks algorithms --quick
```

Every run writes `metrics.csv` (per-round), `trust.csv`, `summary.json` and the resolved `config.yaml` to its output directory. `compare` and the benchmark script also write `comparison.{csv,json,md}` and PNG figures.

### Using it as a library

```python
from trustfed.config import Config
from trustfed.core.runner import Experiment

cfg = Config.load("configs/default.yaml").override(
    {
        "fl.algorithm": "scaffold",
        "security.attack": "label_flip",
        "security.malicious_frac": 0.2,
        "privacy.secure_agg": True,
    }
)
history = Experiment(cfg).run()
print(history.summary["final_accuracy"], history.summary["poisoning_success_rate"])
```

## Configuration

All parameters live in one YAML file, grouped by subsystem (see [`trustfed/config.py`](trustfed/config.py) for every option and its default):

```yaml
name: trustfed
seed: 42
sim:       {num_vehicles: 40, num_rsus: 8, num_edges: 2, rsu_range: 350, predictor: gru}
data:      {num_samples: 12000, partition: dirichlet, dirichlet_alpha: 0.5}
fl:        {rounds: 30, algorithm: fedavg, model: mlp, clients_per_round: 0.5, hierarchical: true}
security:  {selection: trust_energy, aggregation: trust_weighted, alpha: 0.5, beta: 0.2, gamma: 0.3,
            attack: none, malicious_frac: 0.0}
privacy:   {dp: false, secure_agg: false}
compression: {method: none, topk_ratio: 0.1, quant_bits: 8}
```

A config file can inherit from another with `base: other.yaml`.

## Results

All numbers are the **mean ± standard deviation over 5 seeds** (42–46). They come from:

```bash
python experiments/run_benchmarks.py --suite all --seeds 42 43 44 45 46 --jobs 6 --out results/paper
python experiments/plot_trust.py --results results/paper/attacks
```

Default scenario:
- 40 vehicles, 8 RSUs, 2 edge servers, 30 global rounds of 10 s
- Dirichlet(0.5) non-IID data, MLP model
- trust- and energy-aware selection with a GRU mobility predictor

"Acc (last 5)" is the mean test accuracy over the last 5 rounds; single rounds fluctuate. Every table, per-round metric file, per-seed summary and figure is committed under [`results/paper/`](results/paper/), with the exact software versions and git commit in [`results/paper/environment.json`](results/paper/environment.json). [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) gives the exact definition of every metric.

### Robustness to poisoning attacks

The baselines use random selection, no mobility awareness and the named aggregation rule. TrustFed-IoV uses trust-, energy- and mobility-aware selection with trust-weighted aggregation. 30 % of the vehicles are malicious.

| Attack | FedAvg | Median | Krum | **TrustFed-IoV** |
|---|---|---|---|---|
| none (clean) | 0.775 ± 0.040 | 0.755 ± 0.044 | **0.776 ± 0.040** | 0.771 ± 0.026 |
| label flip | 0.637 ± 0.140 | 0.639 ± 0.112 | 0.683 ± 0.082 | **0.776 ± 0.018** |
| sign flip | 0.313 ± 0.092 | 0.314 ± 0.090 | 0.347 ± 0.131 | **0.779 ± 0.027** |
| Gaussian noise | 0.736 ± 0.036 | 0.726 ± 0.017 | 0.753 ± 0.021 | **0.784 ± 0.020** |
| scaling | 0.757 ± 0.058 | 0.756 ± 0.024 | **0.784 ± 0.025** | 0.775 ± 0.038 |
| free rider | 0.684 ± 0.037 | 0.649 ± 0.038 | 0.737 ± 0.022 | **0.770 ± 0.009** |

Attack resilience is accuracy under attack ÷ accuracy of the clean run with the same defence and seed.

| Attack | FedAvg | Median | Krum | **TrustFed-IoV** | TrustFed detection precision / recall |
|---|---|---|---|---|---|
| label flip | 0.82 ± 0.16 | 0.85 ± 0.17 | 0.88 ± 0.11 | **0.99 ± 0.02** | 0.93 / 0.68 |
| sign flip | 0.40 ± 0.11 | 0.42 ± 0.11 | 0.45 ± 0.15 | **1.00 ± 0.01** | 0.96 / 0.65 |
| Gaussian noise | 0.95 ± 0.03 | 0.95 ± 0.04 | 0.97 ± 0.04 | **1.00 ± 0.00** | 0.91 / 0.70 |
| scaling | 0.96 ± 0.04 | 0.98 ± 0.03 | 0.98 ± 0.02 | **0.99 ± 0.02** | – |
| free rider | 0.88 ± 0.08 | 0.86 ± 0.05 | 0.95 ± 0.05 | **0.98 ± 0.02** | 0.91 / 0.78 |

![Accuracy under attack](results/paper/attacks/attack_panels.png)

![Trust of honest vs malicious vehicles](results/paper/attacks/trust_evolution.png)

What the tables show:
- **TrustFed-IoV stays within 1–2 % of its clean accuracy under every attack.** It is also the only defence that withstands sign flipping. A likely reason is that the coordinate-wise median and Krum need a malicious minority in *each* small edge cohort (about 6 vehicles), which random selection often violates at 30 % attackers, whereas trust accumulates evidence across rounds.
- **Detection is conservative.** A vehicle counts as detected when its final trust is below the 0.35 threshold. Precision is high, but some attackers end just above the threshold. They are still neutralised, because their updates receive zero weight whenever they point away from the root reference.
- **Scaling.** Here the scaling attack multiplies an honestly trained update, so it acts like a larger learning rate rather than poison. Median-norm clipping removes the extra magnitude, and these vehicles are (correctly) not flagged.

### FL algorithms

TrustFed-IoV, no attack.

| Algorithm | Acc (last 5) | F1 (last 5) | Rounds to 80 % | Upload (MB) |
|---|---|---|---|---|
| FedAvg | 0.771 ± 0.026 | 0.751 ± 0.038 | 26.0 ± 6.7 | 24.7 |
| FedProx (μ = 0.01) | 0.773 ± 0.028 | 0.753 ± 0.041 | 26.0 ± 6.7 | 24.6 |
| FedNova | 0.784 ± 0.010 | 0.767 ± 0.017 | 25.2 ± 5.9 | 24.6 |
| **FedDyn** | **0.809 ± 0.010** | **0.797 ± 0.013** | **13.6 ± 2.9** | 24.8 |
| SCAFFOLD | 0.760 ± 0.023 | 0.727 ± 0.036 | 26 (1 of 5 seeds) | 49.4 |

- FedDyn converges about twice as fast as the others.
- SCAFFOLD also uploads its control variates, which doubles the upload.
- With one local epoch and μ = 0.01, FedProx is almost identical to FedAvg.

### Communication compression

Compression applies to the vehicle → RSU upload. The global model is broadcast uncompressed (about 27 MB in every run).

| Method | Upload (MB) | Reduction | Acc (last 5) |
|---|---|---|---|
| none (32-bit dense) | 24.7 ± 1.7 | 1× | 0.771 ± 0.026 |
| top-k (10 %) + error feedback | 5.0 ± 0.3 | 4.9× | 0.782 ± 0.023 |
| 8-bit stochastic quantisation | 6.2 ± 0.4 | 4.0× | 0.782 ± 0.021 |
| top-k + quantisation | 3.1 ± 0.2 | 8.0× | 0.765 ± 0.017 |
| top-k + quantisation + adaptive frequency | **2.2 ± 0.1** | **11.3×** | 0.772 ± 0.016 |

Compression saves an order of magnitude of upload traffic with no significant loss of accuracy.

### Privacy

ε is the (ε, δ = 10⁻⁵) budget after 30 rounds for a vehicle that takes part in every round. No amplification by subsampling is claimed.

| Setting | Acc (last 5) | ε | MIA AUC |
|---|---|---|---|
| no privacy | 0.771 ± 0.026 | – | 0.501 ± 0.015 |
| secure aggregation only | 0.774 ± 0.027 | – | 0.498 ± 0.038 |
| local DP, σ = 0.05 / 0.1 / 0.3 | 0.758 / 0.710 / 0.578 | 12 010 / 3 010 / 343 | ≈ 0.50 |
| secure aggregation + distributed DP, σ = 0.1 | 0.759 ± 0.011 | 3 010 | 0.505 ± 0.025 |
| secure aggregation + distributed DP, σ = 0.3 | 0.644 ± 0.027 | 343 | 0.496 ± 0.014 |
| secure aggregation + distributed DP, σ = 0.5 | 0.527 ± 0.019 | 130 | 0.488 ± 0.018 |
| secure aggregation + distributed DP, σ = 1.0 | 0.398 ± 0.065 | 40 | 0.509 ± 0.014 |

- **Secure aggregation is essentially free in accuracy.** It also lowers upload traffic, because rejected vehicles only send a 128-value sketch.
- **Distributed DP under secure aggregation keeps more accuracy than local DP** at the same ε. Each vehicle adds only σC/√3 noise.
- **Single-digit ε is not reachable at this scale.** With 40 vehicles, about 10 participants per round and a 21k-parameter model, it would need far more participants per round.
- **The membership-inference attack finds no measurable leakage** (AUC ≈ 0.5) in any configuration. The small models do not overfit their training data.

### Mobility-aware and energy-aware selection, hierarchy, models

| Setting | Acc (last 5) | V2I packet delivery | Operational vehicles at end | Notes |
|---|---|---|---|---|
| random selection | 0.775 ± 0.014 | 0.860 ± 0.016 | 24.2 ± 2.6 | |
| trust selection | 0.783 ± 0.028 | 0.864 ± 0.017 | 24.2 ± 2.6 | |
| energy-aware selection | 0.780 ± 0.028 | 0.902 ± 0.011 | **26.0 ± 2.1** | |
| trust + energy, GRU predictor (default) | 0.771 ± 0.026 | **0.908 ± 0.011** | 25.2 ± 1.9 | |
| trust + energy, constant-velocity predictor | **0.790 ± 0.007** | **0.908 ± 0.017** | 25.0 ± 2.9 | |
| trust + energy, no mobility awareness | 0.777 ± 0.025 | 0.874 ± 0.012 | 24.4 ± 3.4 | |
| flat FL (no edge layer) | 0.785 ± 0.024 | 0.903 ± 0.010 | 26.0 ± 2.1 | |
| hierarchical, 2 edge rounds per cloud round | **0.822 ± 0.019** | 0.887 ± 0.006 | 19.4 ± 2.2 | converges in 16 rounds; 1.8× traffic, 1.4× energy |
| 1D-CNN (4.2k parameters) | 0.788 ± 0.026 | 0.953 ± 0.005 | 29.2 ± 2.8 | 4.6× less traffic, 44 % less energy |
| Transformer | 0.780 ± 0.051 | 0.919 ± 0.019 | 26.2 ± 2.2 | converges in 13.6 rounds |
| LSTM | 0.642 ± 0.015 | 0.935 ± 0.005 | 27.6 ± 2.3 | |
| XGBoost, centralised / federated bagging (reference, not FL) | 0.931 ± 0.006 / 0.901 ± 0.006 | – | – | |

What this shows:
- **Mobility-aware selection raises the delivery ratio of model transfers** from 0.86–0.87 to 0.91, because vehicles about to leave RSU coverage are avoided. On this Manhattan grid, a constant-velocity predictor is as good as the GRU.
- **Energy-aware selection keeps slightly more vehicles above the participation battery threshold** (26.0 against 24.2 for random selection). The effect is modest at the default weighting (β = 0.2).
- **Extra edge rounds trade communication and energy for accuracy.**
- **Model size dominates the communication and energy cost.**

All results come from a simulation and support relative comparisons between methods, not absolute claims about real deployments.

## Project structure

```
trustfed/
├── config.py            experiment configuration (YAML ⇄ dataclasses)
├── types.py             shared data structures
├── sim/                 vehicular network simulation
│   ├── mobility.py      Manhattan-grid mobility, RSU / edge placement
│   ├── channel.py       V2I channel: path loss, shadowing, Shannon rate
│   ├── energy.py        battery, CMOS training energy, radio energy
│   ├── network.py       packet-level transfers, V2V relaying, PDR / latency / throughput
│   └── predictor.py     GRU / LSTM / Transformer mobility prediction
├── data/                synthetic IoV driving-behaviour dataset, IID / Dirichlet partitioning
├── models/              MLP, CNN, LSTM, Transformer, XGBoost baseline
├── fl/                  local training + FedAvg / FedProx / FedNova / FedDyn / SCAFFOLD
├── security/
│   ├── trust.py         dynamic multi-factor trust evaluation
│   ├── energy_aware.py  energy-aware participation score
│   ├── selection.py     trust / energy / mobility-aware client selection
│   ├── aggregation.py   trust-weighted, median, trimmed mean, Krum
│   ├── attacks.py       poisoning and free-rider adversaries
│   ├── privacy.py       DP + RDP accountant, Shamir sharing, secure aggregation
│   └── compression.py   top-k, quantisation, error feedback, adaptive frequency
├── core/
│   ├── hierarchy.py     RSU / edge server / cloud aggregation
│   └── runner.py        experiment loop and history
├── eval/                metrics and plots
└── cli.py               `trustfed` command-line interface
configs/                 ready-made experiments and benchmark suites
experiments/             benchmark script
tests/                   pytest suite (unit + end-to-end)
```

## Dataset

There is no public dataset that has driving-behaviour labels, vehicle mobility and network conditions for the same vehicles. So the framework generates a **synthetic IoV driving-behaviour dataset** from class-specific physical processes. Each sample is a window of 12 time steps × 8 signals (speed, acceleration, brake, steering, jerk, RPM, lane offset, headway). Each window is labelled *normal*, *aggressive*, *drowsy* or *distracted*. Per-driver style variation and sensor noise make the task non-trivial: centralised models reach about 89–94 % accuracy. Data is spread over vehicles with a Dirichlet(α) label skew to model heterogeneous (non-IID) data.

All results are from this simulation and are meant for relative comparison between methods, not as absolute numbers for real deployments.

## Testing

```bash
pytest                       # unit and end-to-end tests
ruff check .                 # lint
```

GitHub Actions runs linting (ruff, strict formatting), the test suite on Python 3.10–3.12, and two smoke experiments (one clean, one under a sign-flip attack) on every push. The full benchmark suites, optionally over several seeds, can be started manually from the *Benchmarks* workflow.

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017
- Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020
- Wang et al., *Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization* (FedNova), NeurIPS 2020
- Acar et al., *Federated Learning Based on Dynamic Regularization* (FedDyn), ICLR 2021
- Karimireddy et al., *SCAFFOLD: Stochastic Controlled Averaging for Federated Learning*, ICML 2020
- Cao et al., *FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping*, NDSS 2021
- Blanchard et al., *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent* (Krum), NeurIPS 2017
- Yin et al., *Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates* (median, trimmed mean), ICML 2018
- Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning*, CCS 2017
- Shamir, *How to Share a Secret*, CACM 1979
- McMahan et al., *Learning Differentially Private Recurrent Language Models* (DP-FedAvg), ICLR 2018
- Mironov et al., *Rényi Differential Privacy of the Sampled Gaussian Mechanism*, 2019
- Alistarh et al., *QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding*, NeurIPS 2017
- Stich et al., *Sparsified SGD with Memory*, NeurIPS 2018
- Shokri et al., *Membership Inference Attacks Against Machine Learning Models*, IEEE S&P 2017
- Hsu et al., *Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification*, 2019

## Citation

If you use TrustFed-IoV, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a *Cite this repository* button).

## License

[MIT](LICENSE)
