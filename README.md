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

With secure aggregation enabled, the edge server cannot see individual updates. Model quality is therefore scored on a public random projection (JL sketch) of each update, and the weights computed from it are applied inside the masked sum. See [`trustfed/core/hierarchy.py`](trustfed/core/hierarchy.py) for the protocol.

## Features

- **FL algorithms:** FedAvg, FedProx, FedNova, FedDyn, SCAFFOLD
- **Local models:** MLP, 1D-CNN, LSTM, Transformer (PyTorch), plus an XGBoost baseline (centralised and federated bagging)
- **Mobility predictors:** GRU, LSTM, Transformer, or constant-velocity extrapolation
- **Attacks:** label flipping, Gaussian noise, sign flipping, scaling (model replacement), free riding, selfish packet dropping
- **Defences / aggregation rules:** TrustFed trust-weighted aggregation, coordinate median, trimmed mean, (Multi-)Krum, FedAvg
- **Privacy:** DP-FedAvg (clipping + Gaussian noise, distributed across clients) with a Rényi-DP accountant, Bonawitz-style secure aggregation, Shamir secret sharing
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

All numbers come from `python experiments/run_benchmarks.py` with the default settings: 40 vehicles, 8 RSUs, 2 edge servers, 30 global rounds, a Dirichlet(0.5) non-IID split and the MLP model. All runs use seed 42. Accuracy is the mean test accuracy over the last 5 rounds, which smooths out round-to-round noise. The full tables are in [`docs/RESULTS.md`](docs/RESULTS.md).

### Robustness to attacks

Each attack is run with 30 % of the vehicles malicious. The baselines use random client selection and the named aggregation rule. TrustFed-IoV uses trust- and energy-aware selection with trust-weighted aggregation.

| Attack (30 % malicious) | FedAvg | Median | Krum | **TrustFed-IoV** |
|---|---|---|---|---|
| none (clean) | 0.767 | 0.722 | 0.749 | **0.771** |
| label flip | 0.611 | 0.557 | 0.588 | **0.736** |
| sign flip | 0.332 | 0.493 | 0.250 | **0.763** |
| Gaussian noise | 0.748 | 0.738 | **0.791** | 0.755 |
| scaling | **0.836** | 0.740 | 0.794 | 0.734 |
| free rider | 0.707 | 0.635 | 0.726 | **0.773** |

Attack resilience is accuracy under attack divided by clean accuracy, so 1.0 means the attack had no effect. Detection counts a malicious vehicle as caught when its trust ends below the threshold.

| Attack | FedAvg resilience | TrustFed resilience | TrustFed detection precision / recall |
|---|---|---|---|
| label flip | 0.80 | 0.95 | 0.86 / 0.50 |
| sign flip | 0.43 | 0.99 | 0.86 / 1.00 |
| Gaussian noise | 0.98 | 0.98 | 0.83 / 0.83 |
| scaling | 1.00 | 0.95 | 0.00 / 0.00 |
| free rider | 0.92 | 1.00 | 0.92 / 0.92 |

![Accuracy under attack](docs/figures/attack_accuracy.png)

![Trust of honest vs malicious vehicles](docs/figures/trust_evolution.png)

In this setting, the scaling attack multiplies an honestly trained update. It therefore acts like a larger learning rate and does not hurt FedAvg. TrustFed's median-norm clipping removes the extra magnitude, so the attack has no effect, and because these vehicles are otherwise honest they are (correctly) not flagged.

### FL algorithms

These runs use TrustFed-IoV with no attack.

| Algorithm | Accuracy (last 5) | Best | Rounds to 80 % |
|---|---|---|---|
| FedAvg | 0.771 | 0.811 | 29 |
| FedProx (μ = 0.01) | 0.771 | 0.811 | 29 |
| FedNova | 0.789 | 0.797 | – |
| **FedDyn** | **0.834** | **0.862** | **14** |
| SCAFFOLD | 0.752 | 0.756 | – |

With one local epoch and μ = 0.01, the FedProx proximal term barely changes the update, so FedProx ends up almost the same as FedAvg.

### Communication compression

Uploads are the vehicle-to-RSU link that compression targets. The global model is broadcast uncompressed, about 34 MB in every run.

| Method | Upload (MB) | Upload reduction | Accuracy (last 5) |
|---|---|---|---|
| none (32-bit dense) | 31.1 | 1× | 0.771 |
| top-k (10 %) + error feedback | 6.3 | 5.0× | 0.729 |
| 8-bit stochastic quantisation | 7.7 | 4.0× | 0.763 |
| top-k + quantisation | 3.9 | 7.9× | 0.750 |
| top-k + quantisation + adaptive frequency | 2.8 | **11.1×** | 0.727 |

### Privacy, models, selection and hierarchy

| Setting | Accuracy (last 5) | Notes |
|---|---|---|
| no privacy | 0.771 | membership-inference AUC 0.50 |
| secure aggregation | 0.761 | edge never sees individual updates; latency 0.058 s → 0.045 s (sketch-first upload) |
| DP σ = 0.05 / 0.1 / 0.3 | 0.789 / 0.736 / 0.669 | stronger noise costs accuracy |
| DP σ = 0.1 + secure aggregation | 0.745 | |
| 1D-CNN / LSTM / Transformer | 0.770 / 0.645 / 0.784 | CNN has 4.2k parameters, which cuts communication 4.6× |
| random / trust / energy / trust+energy selection | 0.768 / 0.750 / 0.744 / 0.771 | |
| trust+energy without the mobility predictor | 0.774 | |
| flat FL / hierarchical / hierarchical with 2 edge rounds | 0.775 / 0.771 / 0.818 | 2 edge rounds converge in 18 rounds instead of 29, at the cost of extra traffic |
| XGBoost centralised / federated bagging | 0.935 / 0.908 | non-FL reference |

The membership-inference AUC is about 0.5 for every configuration, so the small models barely overfit and leak little membership information. The DP budgets reached in 30 rounds are large: ε ≈ 12 000 / 3 000 / 300 for σ = 0.05 / 0.1 / 0.3 at δ = 1e-5. Meaningful formal guarantees at this model size would need more clients per round or stronger noise; the privacy suite shows the accuracy cost of that trade-off.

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

GitHub Actions runs linting, the test suite on Python 3.10–3.12, and two smoke experiments (one clean, one under attack) on every push. The full benchmark suites can be started manually from the *Benchmarks* workflow.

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

## License

[MIT](LICENSE)
