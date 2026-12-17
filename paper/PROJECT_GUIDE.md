# TrustFed-IoV: Project Guide

## Slide map

| Slide | Topic | Presenter | Guide section |
|---|---|---|---|
| 1–3 | Title, contents, introduction | Ayushman | 1, 2 |
| 4 | Literature review | Anwesha | 2a |
| 5 | Gap analysis | Anwesha | 2a |
| 6 | Objectives | Anwesha | 2a |
| 7 | Architecture | Vivek | 3 |
| 8 | One round (simulator, energy, data) | Vivek | 3, 4.1, 4.2 |
| 9 | Trust model | Ayushman | 4.4 |
| 10 | Selection and aggregation | Vivek | 4.5, 4.6, 4.7 |
| 11 | Privacy | Srija | 4.8 |
| 12 | Compression and setup | Shinjan | 4.9, 4.2 |
| 13 | Attack results | Anwesha | 4.3, 5 |
| 14 | Why it works | Ayushman | 4.4, 5 |
| 15 | Algorithms and compression results | Shinjan | 5 |
| 16 | Privacy, selection, hierarchy results | Srija | 5 |
| 17 | Conclusion / future scope | Ayushman / Shinjan | 6, 7 |
| 18–19 | References, thank you | Ayushman | – |

Code paths below are relative to the repo root; `file:line` points at the exact line.

## 1. Summary

**Title:** TrustFed-IoV: A Secure, Trust- and Energy-Aware Hierarchical Federated Learning Framework for the Internet of Vehicles.

**What it does:** vehicles train one shared model without sending their data. The model stays accurate when 30% of vehicles are malicious, while protecting privacy, reducing upload size and respecting battery limits.

**Main mechanisms:**
- trust score per vehicle from five behaviours;
- participants chosen by trust, battery and predicted time in RSU range;
- updates weighted by trust;
- secure aggregation hides individual updates from the servers;
- uploads compressed 11.3×.

**Main result:** under sign flipping, FedAvg / Median / Krum drop to 0.31–0.35 accuracy; TrustFed-IoV keeps 0.779 (clean accuracy is 0.771).

**Deliverables:**
- Python package `trustfed`: packet-level vehicular simulator + FL engine (PyTorch);
- 137 tests, GitHub Actions CI (ruff + tests on Python 3.10–3.12);
- 7 benchmark suites × 5 seeds, results in `results/paper/`;
- project report, slides, IEEE paper.

## 2. Problems and mechanisms

| Problem | Mechanism |
|---|---|
| Malicious vehicles (poisoning) | Multi-factor trust, trust-weighted aggregation, median-norm clipping |
| Free riders | Model-quality score against a clean root dataset |
| Privacy leakage | Secure aggregation (pairwise masks + Shamir) and differential privacy |
| Limited bandwidth | Top-k, 8-bit quantisation, error feedback, adaptive upload skipping |
| Mobility | GRU/LSTM/Transformer predicts time left in RSU coverage |
| Limited energy | Energy-aware participation score |
| Non-IID data | FedProx, FedNova, FedDyn, SCAFFOLD |
| Scale and latency | Vehicle → RSU → edge server → cloud |

Each problem is studied separately in the literature. This project combines all of them in one pipeline and measures the combined effect.

## 2a. Literature, gaps, objectives (slides 4–6)

| Area | Works | Missing for IoV |
|---|---|---|
| Non-IID FL | FedAvg, FedProx, FedNova, FedDyn, SCAFFOLD | Assume honest clients, flat topology |
| Robust aggregation | Krum, median, trimmed mean | No memory; need honest majority in every group |
| Trust bootstrapping | FLTrust (root dataset) | Per-round only; needs plaintext updates |
| Vehicular reputation | Kang et al. (beta reputation) | Used for selection only, not weighting; no mobility |
| Privacy | Secure aggregation, Shamir, DP-SGD, RDP | Hides the updates defences need |
| Communication | Top-k, DGC, QSGD, LAG | Tested in honest, flat settings |
| Hierarchical / vehicular FL | HierFAVG, FedCS, Lu et al. | No trust, battery or dwell time |

**Gaps:** (1) robustness without memory; (2) trust uses only network or only model evidence, and only for selection; (3) privacy vs. robustness; (4) resources optimised separately.

**Novelty claim:** persistent multi-factor trust that drives both selection and aggregation, computed from sketches so it works inside secure aggregation, evaluated jointly with compression, energy and mobility in one simulator.

**Objectives (7):** trust-based selection; energy-aware participation; trust-weighted aggregation; privacy; communication efficiency; mobility awareness; hierarchical FL.

## 3. Architecture and one round

**Slides 7–8.** Code: round loop `trustfed/core/runner.py:387` (`run_round`); eligibility `runner.py:408`; selection call `runner.py:422`; attack applied `runner.py:373`; DP noise `runner.py:473`; cloud reference `runner.py:453`; edge aggregate `runner.py:512`; forgiveness `runner.py:549`; cloud aggregate `runner.py:562`. Edge server `trustfed/core/hierarchy.py:215`, cloud server `hierarchy.py:488`.

| Tier | Count | Role |
|---|---|---|
| Vehicles | 40 | Private data, local training, DP, compression, upload |
| RSUs | 8 | Radio access (350 m range); secure-aggregation groups formed per RSU |
| Edge servers | 2 | Score updates, update trust, aggregate their region |
| Cloud | 1 | Global model, root dataset (200 samples), FL server rule, evaluation |

One round = 10 s of simulated time:
1. Simulator moves vehicles, drains batteries, simulates V2V relaying.
2. Each vehicle gets trust, mobility stability and energy score.
3. Select 50% of eligible vehicles (alive, in coverage, battery ≥ 15%).
4. Selected vehicles download, train 1 epoch, add DP/compression, upload. Transfers can fail.
5. Each edge scores updates against the cloud reference, updates trust, aggregates.
6. Cloud combines regional updates with the FL rule and evaluates.

A 60 s warm-up before round 1 trains the mobility predictor.

## 4. Mechanisms (by presenter)

### 4.1 Simulation (Vivek)
**Slide 8.** Code: mobility `trustfed/sim/mobility.py:47`; channel `trustfed/sim/channel.py:37` (path loss `:51`, rate `:68`, packet success `:78`); packets/transfer `trustfed/sim/network.py:153`; energy `trustfed/sim/energy.py:51` (training `:76`, radio `:86`); forwarding / reliability reputation `network.py:108` / `:112`; settings `trustfed/config.py:50` (min battery).
- **Mobility:** Manhattan grid 2000 × 2000 m, 250 m blocks. At intersections: straight 0.5, left/right 0.25 each. Speed 8–22 m/s, mean-reverting random walk.
- **Channel:** log-distance path loss (exponent 2.7), 4 dB shadowing, 5.9 GHz, 23 dBm transmit, −95 dBm noise, 10 MHz. Rate = Shannon capacity, capped at 27 Mbit/s.
- **Packets:** 1500 bytes, up to 4 attempts. Transfer fails if a packet runs out of retries, the vehicle leaves coverage, or the battery dies.
- **Energy:** training `E = κ · cycles · f²` (κ = 10⁻²⁷), CPU 1–3 GHz. Radio = (transmit power ÷ 0.35 + 0.5 W) × airtime. Baseline 0.5–1 W. Battery 3000 J, starts at 5–100%.
- **V2V relaying:** honest vehicles forward 95%, malicious 30%.

### 4.2 Data and models (Shinjan)
**Slides 8, 12.** Code: generator `trustfed/data/iov_dataset.py:165`, class order `iov_dataset.py:42`; Dirichlet split `trustfed/data/partition.py:58`; data quality `partition.py:101`; models `trustfed/models/nets.py` (MLP `:20`, CNN `:38`, LSTM `:57`, Transformer `:70`); local training `trustfed/fl/client.py:81`; XGBoost `trustfed/models/xgb.py`.
- **Dataset:** synthetic driving telemetry (no public dataset has behaviour labels plus mobility and network data).
  - Sample = 12 time steps × 8 signals (speed, acceleration, brake, steering, jerk, RPM, lane offset, headway).
  - 4 classes: normal, aggressive, drowsy, distracted.
  - 12 000 samples, 20% test.
- **Split:** Dirichlet α = 0.5 (skewed class mix per vehicle; smaller α = more skew).
- **Root dataset:** 200 clean samples at the cloud, used only for the reference update.
- **Models:** MLP (default, ~21k params), 1D-CNN, LSTM, Transformer; XGBoost as non-neural baseline.
- **Training:** SGD, 1 epoch, batch 32, lr 0.05.
- **Data quality:** `D = 0.5·min(n/n_max, 1) + 0.5·(label entropy / log 4)`.

### 4.3 Threat model (Anwesha)
**Slide 13.** Code: `trustfed/security/attacks.py` (label flip `:58`, sign flip / scaling / Gaussian `:66`, free rider claims `:80`); applied in `runner.py:373`; malicious relaying `network.py:76`.
- 30% malicious. They skip DP and forward only 30% of relayed packets.
- Attacks (scale 5):

| Attack | Attacker sends |
|---|---|
| Label flip | Honest training on flipped labels `y → 3 − y` |
| Gaussian | Random noise with the update's statistics |
| Sign flip | `−5 × Δ` |
| Scaling | `5 × Δ` (correct direction, too large) |
| Free rider | No training, near-zero noise, claims 5× samples and data quality 1 |

- Servers are honest-but-curious. The attacker does not know the root dataset.

### 4.4 Trust model (Ayushman)
**Slides 9, 14.** Code: `trustfed/security/trust.py` — raw trust `:112`, quality gate `:117`, EMA up/down `:160`, quality score `:184` (ReLU `:227`, size penalty `:235–236`); cohort normalisation `trustfed/core/hierarchy.py:142`; trust update at edge `hierarchy.py:330`; failed-transfer penalty `hierarchy.py:306`; forgiveness `runner.py:549`; weights and threshold `trustfed/config.py:108–121`.
Start at 0.5. Five factors in [0, 1]:

| Factor | Weight | Measured as |
|---|---|---|
| Model quality `q` | 0.40 | Agreement with the cloud reference update |
| Packet forwarding | 0.15 | Beta reputation `(s+1)/(n+2)`, decays 0.97 per second |
| Upload reliability | 0.15 | Beta reputation of successful transfers |
| Mobility stability | 0.15 | Predicted share of next round in coverage |
| Participation | 0.15 | Times selected ÷ fleet selection rate |

**Model quality:**
- `ReLU(cos(Δ_i, Δ_ref)) × magnitude penalty`.
- ReLU gives 0 to updates pointing away from the reference (sign flip, noise).
- Magnitude penalty hits updates > 2× bigger or smaller than the cohort median (scaling, free riders).
- Divided by half the cohort median score, so an honest update scores ~1.
- Smoothed over rounds with memory 0.5.

**Rules:**
- **Quality gate:** trust × `min(1, q / 0.15)`. Rejected updates send trust to 0 whatever the other factors are.
- **Asymmetric EMA:** memory 0.36 when trust falls, 0.6 when it rises. Stops on-off attackers.
- **Forgiveness:** unseen vehicles drift 3% toward 0.5. Not applied if low trust comes from rejected updates.
- Failed download/upload: −0.05.
- Trust < 0.35: excluded from selection.

### 4.5 Energy score and mobility prediction (Vivek)
**Slide 10.** Code: energy score `trustfed/security/energy_aware.py:22`; predictor `trustfed/sim/predictor.py:75` (fit `:168`, dwell `:228`, stability `:246`).
- `E = 0.4·battery + 0.2·CPU/3GHz + 0.2·stability + 0.2·SNR/30dB`.
- Predictor: GRU (default), LSTM, Transformer, constant velocity, or off. Input: last 5 positions/velocities. Output: next 10 s, as a correction on top of constant velocity.
- `stability = predicted seconds in current RSU coverage / 10`.

### 4.6 Client selection (Vivek)
**Slide 10.** Code: `trustfed/security/selection.py` — score `:78`, threshold filter and exploration `:120`, Gumbel-top-k `:123`.
- Score `s = (0.5·T + 0.2·E + 0.2·S) / 0.9`.
- Trust < 0.35 removed first.
- 10% of slots random (exploration); rest sampled from softmax(score / 0.1) without replacement (Gumbel-top-k).
- Policies compared: random, trust, energy, trust_energy (default), trust_energy with CV predictor, trust_energy without predictor.

### 4.7 Aggregation (Anwesha: edge; Shinjan: cloud rules)
**Slides 10, 15.** Code: edge weights `trustfed/core/hierarchy.py:232` (zero weight for wrong direction `:254`); `trust_weights` `trustfed/security/aggregation.py:30`; clipping `hierarchy.py:341` / `aggregation.py:108`; baselines `aggregation.py` (median `:58`, trimmed mean `:70`, Krum `:81`); cloud merge `hierarchy.py:511`; server rules `trustfed/fl/algorithms.py` (FedAvg `:54`, FedProx `:112`, FedNova `:118`, FedDyn `:135`, SCAFFOLD `:154`).
**Edge:**
- Weight `w = 0.5·T + 0.2·E + 0.3·D`; 0 if trust < 0.35 or the update points away from the reference.
- Every update clipped to the cohort median norm (this neutralises scaling).
- Regional update `Δ_e = Σ w_i · s_i · Δ_i`.
- Baselines: FedAvg, coordinate-wise median, trimmed mean, Multi-Krum.

**Cloud:**

| Algorithm | Idea |
|---|---|
| FedAvg | Weighted average |
| FedProx | Penalty `μ/2·‖w − w_global‖²`, μ = 0.01 |
| FedNova | Normalise each update by its number of local steps |
| FedDyn | Dynamic regulariser + server state `h` |
| SCAFFOLD | Control variates correct drift; uploads them too (2× upload) |

Sample counts and FedDyn/SCAFFOLD state use only accepted updates. Client state is saved only if the update is accepted.

### 4.8 Privacy (Srija)
**Slides 11, 16.** Code: sketch `trustfed/core/hierarchy.py:136` (128 dims `:94`, used at `:320`); RSU masked sum `hierarchy.py:175` (threshold `:195`); `trustfed/security/privacy.py` — DP `clip_and_noise` `:55`, RDP accountant `:108`, Shamir `:158` / `:183`, `SecureAggregator` `:202`, mask `:260`, unmask `:272`; MIA `trustfed/eval/metrics.py:92`.
Secure aggregation hides updates, but trust needs to inspect them. Solution: two phases.
1. **Sketch:** each vehicle uploads a 128-number random projection (JL sketch) of its update. It keeps lengths and angles approximately, so the edge computes quality, trust and clipping from it.
2. **Masked upload:** edge returns `w_i`, `s_i`; vehicle uploads `w_i·s_i·Δ_i + mask_i`.
   - Pairwise masks cancel in the sum.
   - Keys Shamir-shared, threshold `max(3, ⌈0.6·n⌉)`; dropouts recovered.
   - A sum is released only with ≥ 3 vehicles.
- Vehicles rejected in phase 1 never upload the full update: 29% less upload.

**Differential privacy:**
- Clip to norm C, add Gaussian noise: `σC` alone (local DP), `σC/√3` with secure aggregation (distributed DP; every visible sum has ≥ 3 vehicles).
- Rényi DP accounting, δ = 10⁻⁵, no subsampling amplification (selection is not uniform).
- Leakage measured with a loss-threshold membership-inference attack (AUC 0.5 = guessing).

**Simplifications:** real-valued masks (not finite field); small key group (prime 2⁶¹−1); sketch assumed to match the masked update; SCAFFOLD control variates unprotected.

### 4.9 Compression (Shinjan)
**Slides 12, 15.** Code: `trustfed/security/compression.py` — compressor `:35`, compress (top-k + quantise + residual) `:73`, quantise `:57`, adaptive frequency `:150` / `:193`.
- **Top-k:** largest 10% of values as (index, value).
- **Quantisation:** QSGD-style 8-bit stochastic rounding (unbiased).
- **Error feedback:** unsent part added to the next update.
- **Adaptive frequency:** skip if update < 0.5× fleet average norm, or SNR < 5 dB and update below average. Max 2 skips in a row.

## 5. Results

**Slides 13–16.** All numbers: `results/paper/SUMMARY.md`; per-run files `results/paper/<suite>/<variant>/seed<N>/summary.json`; metrics code `trustfed/eval/metrics.py` (attack success `:61`, resilience `:85`, detection `:127`).

Mean over 5 seeds. Headline metric: accuracy averaged over the last 5 rounds.

### Attacks (30% malicious)

| Attack | FedAvg | Median | Krum | TrustFed-IoV |
|---|---|---|---|---|
| None | 0.775 | 0.755 | 0.776 | 0.771 |
| Label flip | 0.637 | 0.639 | 0.683 | **0.776** |
| Sign flip | 0.313 | 0.314 | 0.347 | **0.779** |
| Gaussian | 0.736 | 0.726 | 0.753 | **0.784** |
| Scaling | 0.757 | 0.756 | **0.784** | 0.775 |
| Free rider | 0.684 | 0.649 | 0.737 | **0.770** |

- Resilience (attack ÷ clean): TrustFed-IoV 0.98–1.00; baselines down to 0.40.
- Detection: precision 0.91–0.96, recall 0.65–0.78.
- Label-flip poisoning success: 0.056 vs 0.20–0.23.
- Median/Krum fail under sign flip: they need an honest majority in every group; about 10 vehicles train per round across 2 edges (~5 per edge), so some groups have an attacker majority. Trust remembers across rounds.
- Scaling: never detected (precision and recall 0). Direction is honest and clipping removes the excess, so it does no harm.

### Other suites

| Topic | Result |
|---|---|
| FL algorithms | FedDyn best: 0.809, 80% in 13.6 rounds (FedAvg ~26). SCAFFOLD weakest (0.760), 2× upload. |
| Compression | Upload 24.7 → 2.2 MB (11.3×), accuracy 0.772 vs 0.771. |
| Secure aggregation | Accuracy 0.774, 29% less upload. |
| DP | Accuracy drops with noise. SA+DP 0.759 vs local DP 0.710 at ε = 3010. σ = 1: ε = 40, accuracy 0.398. |
| Membership inference | AUC ≈ 0.5 everywhere, even without protection (no overfitting; not proof of privacy). |
| Selection | Mobility-aware: V2I delivery 0.860 → 0.908. Energy-aware: 26.0 vs 24.2 vehicles operational. |
| Hierarchy | Flat 0.785 ≈ hierarchical 0.771. Two edge rounds: 0.822 (best), 1.8× traffic, 2× latency. |
| Models | 1D-CNN: 0.788, 4.6× less traffic, 44% less energy than MLP. LSTM: 0.642. |
| XGBoost | 0.931 centralised, 0.901 federated (hand-made features, no security pipeline). |

## 6. Limitations

1. Simulated data and network: relative comparisons only.
2. Small scale (40 vehicles, 5 seeds); many clean differences are within one std.
3. ε is large; meaningful DP needs many more participants per round.
4. Only non-adaptive attacks tested.
5. Secure-aggregation simplifications (4.8).
6. Detection recall ~0.7 after 30 rounds (trust decays slowly by design; bad updates still get weight 0 immediately).
7. Constant-velocity predictor matched the GRU (grid mobility is regular).

## 7. Viva questions

**Why FL instead of uploading data?** Privacy (location and driving style identify people), bandwidth, latency.

**Difference from FLTrust?** FLTrust scores each update alone, every round, in plaintext. Ours is persistent, includes network behaviour and mobility, drives both selection and weights, and works inside secure aggregation via sketches.

**How is trust computed under secure aggregation?** Phase 1: 128-number random projection (preserves angles and lengths). Phase 2: masked, pre-weighted update.

**Can an attacker send an honest sketch and a poisoned update?** Yes; stated limitation. Needs commitments or zero-knowledge proofs (future work).

**Why does trust fall faster than it rises?** Stops on-off attacks. Memory 0.36 falling, 0.6 rising.

**What is the quality gate for?** Without it, a poisoner with perfect forwarding and uploads keeps high trust.

**Why did Krum and Median fail under sign flip?** Honest majority needed in every group; small edge cohorts break that. Trust accumulates across rounds; the root reference needs no majority.

**Why is scaling not detected?** Honest direction; clipping removes the size. Resilience 0.99. A scaled poisoned update would be a harder test.

**Recall ~0.7 — weak?** Trust declines slowly so honest vehicles are not excluded (precision 0.91–0.96). Bad updates get weight 0 immediately, so accuracy is protected anyway.

**ε is 40 to 12 000 — is DP meaningless?** At 40 vehicles, yes for formal guarantees. The experiments measure the accuracy cost and show distributed DP beats local DP at equal ε.

**Why is MIA AUC 0.5 without privacy?** Small models, 30 rounds, noisy data: no overfitting. Not proof of privacy.

**Why synthetic data?** No public dataset with behaviour labels plus mobility and network data. Physical processes with class overlap and noise; XGBoost reaches 0.93, so it is learnable but not trivial.

**Why Dirichlet α = 0.5?** Standard non-IID benchmark (Hsu et al. 2019); strongly skewed class mix per vehicle.

**Why FedAvg as the default cloud rule if FedDyn is best?** Same rule as the baseline, so the comparison isolates our security layer; stateless (vehicles come and go); needs only a sum, so it fits secure aggregation. FedDyn is the recommended option when non-IID drift dominates.

**Does the attacker do damage before its trust drops?** No. An update pointing away from the reference gets weight 0 in the same round (`hierarchy.py:254`). Trust only stops it being selected later.

**Selection score vs. aggregation weight?** Selection (before training) uses stability S: will the upload arrive. Aggregation (after upload) uses data quality D: how useful is the update.

**Compute cost?** MLP has 20,932 parameters (~84 KB). 30 rounds run in ~1.1 s on a laptop CPU; a full run with setup ~10 s; all 280 runs ~6 min of round time.

**Why is FedDyn best?** Its regulariser corrects drift toward each vehicle's skewed local optimum. 80% in about half the rounds, no extra traffic.

**Why is SCAFFOLD worst?** Needs many local steps and stable participation; we use 1 epoch and trust-filtered participation. Also 2× upload.

**Does the hierarchy hurt accuracy?** No; flat and hierarchical are within one std. It enables per-region trust and secure aggregation. Two edge rounds: 0.822, at 1.8× traffic, 2× latency.

**Why no accuracy loss from compression?** Error feedback delays information instead of dropping it.

**How do you know it is not luck?** 5 seeds, mean ± std, differences within one std treated as equal. Same seed + same versions = identical results; environment saved in `environment.json`.

**Next steps?** Real data and traffic simulators (SUMO + network simulator), finite-field secure aggregation with sketch-consistency proofs, adaptive attackers, larger fleets for DP, learned trust weights, real on-board hardware.

## 8. Glossary

| Term | Meaning |
|---|---|
| IoV / VANET | Internet of Vehicles / vehicular ad hoc network |
| V2I / V2V | Vehicle-to-infrastructure / vehicle-to-vehicle |
| RSU / OBU | Road-side unit / on-board unit |
| Non-IID | Clients' data distributions differ |
| Byzantine | Participant that behaves arbitrarily or maliciously |
| Root dataset | Small clean dataset at the cloud for the reference update |
| EMA | Exponential moving average |
| Beta reputation | `(successes + 1) / (total + 2)` |
| JL sketch | Random projection keeping lengths and angles approximately |
| Shamir sharing | Secret split into n shares; any t rebuild it |
| DP, ε, δ | Differential privacy; smaller ε = stronger privacy |
| RDP | Rényi DP, tighter privacy accounting over rounds |
| MIA | Membership-inference attack |
| PDR | Packet delivery ratio |
| Last-5 accuracy | Mean test accuracy over the final 5 rounds |
| Resilience | Accuracy under attack ÷ clean accuracy |
