# TrustFed-IoV: Project Guide

Everything the team needs to know to present, explain and defend the project.
Read sections 1–6 fully. Sections 7–8 are reference material. Section 9 is the viva practice.

---

## 1. The project in a nutshell

**Title.** TrustFed-IoV: A Secure, Trust- and Energy-Aware Hierarchical Federated Learning Framework for the Internet of Vehicles.

**One-sentence pitch.** Vehicles train a shared model without sharing their data, and the system stays accurate even when 30% of the vehicles are malicious. It does this while protecting privacy, saving bandwidth and respecting battery limits.

**Elevator pitch (30 seconds).**
Connected vehicles produce sensitive data such as location traces and driving style. Federated learning (FL) keeps that data on the vehicle and shares only model updates. Plain FL, however, assumes honest clients, stable links and unlimited energy, and none of these hold on the road.

We built a framework that solves this. It:
- scores every vehicle's trustworthiness from five behaviours;
- picks participants by trust, battery and how long they will stay in range of a road-side unit;
- weights their updates by trust;
- hides individual updates from the servers with secure aggregation;
- compresses uploads 11×.

Under a sign-flipping attack, standard methods drop to 31–35% accuracy, while ours keeps 77.9%, the same as without any attack.

**What we actually delivered:**
1. A Python package, `trustfed`, with a packet-level vehicular network simulator and an FL engine (PyTorch).
2. 137 automated tests and GitHub Actions CI (lint plus tests on Python 3.10–3.12).
3. Benchmarks over 7 experiment suites × 5 random seeds, with all results committed in `results/paper/`.
4. The project report (64 pages) in the department template.

---

## 2. The problem: why plain FL fails in vehicles

| Problem in the IoV | What goes wrong with plain FedAvg | Our mechanism |
|---|---|---|
| Malicious vehicles (poisoning) | One bad update can wreck the average | Multi-factor trust, trust-weighted aggregation, norm clipping |
| Free riders | They get the model without contributing | Model-quality score against a clean root dataset |
| Privacy leakage | Updates leak training data (gradient inversion, membership inference) | Secure aggregation (pairwise masks + Shamir) and differential privacy |
| Limited bandwidth | Full 32-bit models are large | Top-k sparsification, 8-bit quantisation, adaptive upload skipping |
| Mobility | A vehicle leaves RSU coverage mid-upload, and the work is wasted | GRU/LSTM/Transformer predicts dwell time in coverage |
| Limited energy | The same vehicles get drained | Energy-aware participation score |
| Non-IID data | Every driver's data differs, so models drift | FedProx / FedNova / FedDyn / SCAFFOLD supported |
| Scale and latency | One cloud server is far away | Hierarchy: vehicle → RSU → edge server → cloud |

**Key point for the viva:** each problem has been studied *separately* in the literature. Our contribution is making all of these mechanisms work *together* in one pipeline, and measuring their combined effect.

---

## 3. Architecture and the round pipeline

### Four tiers (Figure 4.1)

| Tier | Role |
|---|---|
| **Vehicles** (40) | Hold private data, train locally, apply DP and compression, upload |
| **RSUs** (8) | Radio access points (350 m range); secure-aggregation groups are formed per RSU |
| **Edge servers** (2) | Each covers a region: scores updates, updates trust, aggregates its region |
| **Cloud** (1) | Global model, the small clean **root dataset** (200 samples), FL server rule, evaluation |

### One global round (10 s of simulated time; Figure 4.2)

1. **Vehicle layer.** The simulator moves vehicles, drains batteries and simulates V2V relaying.
2. **Scoring.** The system reads each vehicle's trust, predicts its mobility stability and computes its energy score.
3. **Client selection.** It picks 50% of eligible vehicles. Eligible means alive, in coverage and with battery ≥ 15%.
4. **Local training.** Selected vehicles download the model, train for 1 epoch, optionally add DP noise and compression, and upload. Transfers can fail.
5. **Edge aggregation.** Each edge scores updates against the cloud's reference update, updates trust and forms a trust-weighted (optionally secure) regional update.
6. **Cloud aggregation.** The cloud combines the regional updates with the FL algorithm's rule and evaluates the result.

Before round 1 there is a 60 s warm-up, whose trajectories train the mobility predictor.

---

## 4. Every mechanism explained

### 4.1 Simulation (owner: Vivek)

- **Mobility.** Manhattan grid 2000 × 2000 m with 250 m blocks. At an intersection a vehicle goes straight with probability 0.5 or turns left/right with probability 0.25 each. Speed is 8–22 m/s with a mean-reverting random walk.
- **Channel.** Log-distance path loss (exponent 2.7) with 4 dB shadowing at 5.9 GHz. Transmit power is 23 dBm, noise −95 dBm and bandwidth 10 MHz. The rate is the Shannon capacity capped at 27 Mbit/s, the highest 802.11p / C-V2X rate in 10 MHz.
- **Packets.** 1500-byte packets with up to 4 attempts (ARQ). A transfer fails if:
  - a packet runs out of retries;
  - the vehicle leaves coverage;
  - the battery dies.
- **Energy.**
  - Training energy follows the CMOS model `E = κ · cycles · f²` (κ = 10⁻²⁷), with CPU speed 1–3 GHz.
  - Radio energy is transmit power ÷ 0.35 amplifier efficiency, plus 0.5 W circuit power, multiplied by airtime.
  - The baseline draw is 0.5–1 W.
  - The battery holds 3000 J and starts between 5% and 100% charged.
- **V2V relaying.** Honest vehicles forward 95% of relay requests; malicious ones forward only 30%.

### 4.2 Data and models (owner: Shinjan)

- **Dataset.** Synthetic driving telemetry, because no public dataset combines behaviour labels with mobility and network data.
  - Each sample is a window of 12 time steps × 8 signals: speed, acceleration, brake, steering, jerk, RPM, lane offset and headway.
  - There are 4 classes: normal, aggressive, drowsy, distracted.
  - The dataset has 12 000 samples, with 20% held out as the test set.
- **Non-IID split.** Dirichlet with α = 0.5: each vehicle gets a skewed mix of classes. A smaller α means more skew.
- **Root dataset.** 200 clean samples kept by the cloud and used only to compute the trusted reference update.
- **Models.** MLP (default, about 21k parameters), 1D-CNN, LSTM and a tiny Transformer. XGBoost is a non-neural baseline.
- **Training.** SGD for 1 epoch, batch 32, learning rate 0.05.
- **Data quality** `D_i = 0.5·min(n_i/n_max, 1) + 0.5·(label entropy / log 4)`. More data and more balanced labels give a higher D.

### 4.3 Threat model (owner: Anwesha)

- 30% of vehicles are malicious in the attack experiments. They skip DP clipping and forward only 30% of relayed packets.
- Five attacks (scale s = 5):

| Attack | What the attacker sends |
|---|---|
| Label flip | Trains honestly on labels flipped `y → 3 − y` (data poisoning) |
| Gaussian | Random noise matching the update's statistics |
| Sign flip | `−5 × Δ` (the update pushed in the wrong direction) |
| Scaling | `5 × Δ` (an honest direction, but too large) |
| Free rider | No training; near-zero noise, claims 5× samples and perfect data quality |

- Servers are **honest-but-curious**: they follow the protocol but would like to see individual updates.
- The attacker does **not** know the root dataset.

### 4.4 Trust model (owner: Ayushman). The heart of the project

Every vehicle starts at trust **0.5**. Five factors, each in [0, 1]:

| Factor | Weight | How it is measured |
|---|---|---|
| Model quality `q` | **0.40** | Agreement of the update with the cloud's reference update (FLTrust-style) |
| Packet forwarding | 0.15 | Beta reputation `(s+1)/(n+2)` of V2V packets relayed, decaying 0.97 per second |
| Communication reliability | 0.15 | Beta reputation of successful uploads |
| Mobility stability | 0.15 | Predicted fraction of the next round in coverage |
| Participation | 0.15 | Times selected, relative to the fleet-wide selection rate |

**Model quality.**
- Raw score: `ReLU(cos(Δ_i, Δ_ref)) × magnitude penalty`.
  - The ReLU gives **0** to any update pointing away from the reference, which catches sign flip and random noise.
  - The magnitude penalty catches updates more than 2× bigger or smaller than the cohort median, which catches scaling and free riders.
- The score is divided by half the cohort's median score, so a normal honest update scores about 1 even with non-IID data.
- It is smoothed over rounds with memory 0.5, so one odd honest update does not ruin a vehicle.

**Three design choices to remember (and defend):**
1. **Quality gate.** Raw trust is multiplied by `min(1, q / 0.15)`. Good networking cannot compensate for bad updates: if your updates are rejected, your trust goes to 0 regardless of the other factors.
2. **Asymmetric EMA.** Trust falls with memory 0.36 but rises with memory 0.6, so trust is lost faster than it is gained. This defends against "on-off" attackers who alternate good and bad behaviour.
3. **Forgiveness.** A vehicle not seen in a round drifts back 3% toward 0.5, so honest vehicles hurt by bad luck on the channel can recover. Vehicles whose low trust comes from rejected updates get **no** forgiveness.

Further rules:
- A failed download or upload costs −0.05 trust.
- Vehicles below the **trust threshold of 0.35** are excluded from selection.

### 4.5 Energy score and mobility prediction (owner: Vivek)

- **Energy score:** `E_i = 0.4·battery + 0.2·CPU/3GHz + 0.2·mobility stability + 0.2·SNR/30dB`.
- **Mobility predictor.** GRU by default; LSTM, Transformer and constant-velocity are also available, and `off` disables it.
  - It takes the last 5 positions and velocities and predicts the next 10 s.
  - The network predicts a *correction* on top of constant-velocity extrapolation, so an untrained network falls back to the simple predictor.
- **Mobility stability:** `S_i = (seconds predicted to stay in the current RSU's coverage) / 10`.

### 4.6 Client selection (owner: Vivek)

- **Score:** `s_i = (0.5·T_i + 0.2·E_i + 0.2·S_i) / 0.9`.
- Vehicles with trust < 0.35 are removed first.
- **10% of slots are filled at random (ε-greedy exploration)**, so new vehicles get a chance. The rest are sampled from softmax(score / 0.1) without replacement, using the Gumbel-top-k trick.
- The strategies compared are random, trust, energy, trust_energy (default), trust_energy with the constant-velocity predictor, and trust_energy without a predictor.

### 4.7 Aggregation (owners: Anwesha for the edge, Shinjan for the cloud rules)

**Edge level:**
- Weight: `w_i = 0.5·T_i + 0.2·E_i + 0.3·D_i`. It is set to **0** if trust is below 0.35 or the update points away from the reference.
- Every update is first **clipped to the cohort's median norm**. This is why scaling attacks do no harm.
- Regional update: `Δ_e = Σ w_i · s_i · Δ_i`.
- **Baselines:** FedAvg (sample-weighted), coordinate-wise median, trimmed mean and Multi-Krum.

**Cloud level (five FL algorithms):**

| Algorithm | Idea in one line |
|---|---|
| FedAvg | Weighted average of updates |
| FedProx | Adds a penalty `μ/2·‖w − w_global‖²` to keep local models close (μ = 0.01) |
| FedNova | Normalises each update by its number of local steps (fixes objective inconsistency) |
| FedDyn | Dynamic regulariser plus server state `h` so that local optima match the global optimum |
| SCAFFOLD | Control variates correct client drift; it must upload them too (2× upload) |

Statistics such as sample counts and the FedDyn/SCAFFOLD state use only **accepted** updates, so rejected attackers cannot leak into them. Client state is committed only if the server accepts the update.

### 4.8 Privacy (owner: Srija)

**The conflict we had to solve:** secure aggregation hides individual updates, but trust scoring needs to see each update. Our answer is a **two-phase protocol** (Figure 4.4):

1. **Phase 1 (sketch).** Each vehicle uploads a 128-number random projection of its update, a Johnson–Lindenstrauss sketch. Random projections approximately preserve lengths and angles, so the edge computes quality, trust and clipping from sketches only.
2. **Phase 2 (masked upload).** The edge sends back each vehicle's weight `w_i` and clip factor `s_i`. The vehicle uploads `w_i·s_i·Δ_i + mask_i`.
   - The masks are pairwise: vehicle i adds `PRG(k_ij)` and vehicle j subtracts it, so all masks cancel in the sum.
   - Each vehicle's secret key is split with **Shamir secret sharing**, threshold `max(3, ⌈0.6·n⌉)`. If a vehicle drops out, the survivors rebuild its key and remove its leftover masks.
   - A group sum is released only if **at least 3 vehicles** survived, so the edge never sees an individual update.

A useful side effect: vehicles rejected in phase 1 never upload their full update, which saves 29% of upload traffic.

**Differential privacy:**
- Each honest vehicle clips its update to norm C and adds Gaussian noise.
  - Without secure aggregation the noise is `σC` (local DP).
  - With secure aggregation it is `σC/√3` (distributed DP). Every visible sum contains at least 3 vehicles, so the total noise is still ≥ σC.
- **Accounting** uses Rényi DP, giving (ε, δ) at δ = 10⁻⁵. Sampling rate q = 1: we do not claim subsampling amplification, because trust-based selection is not uniform random sampling.
- **Empirical leakage** is measured with a loss-threshold membership-inference attack, reported as AUC (0.5 = attacker guesses at random).

**Honest simplifications (say these before being asked):**
- The masks are real numbers, not elements of a finite field.
- The key-agreement group is small (the prime 2⁶¹−1).
- We assume a vehicle sketches the same update it masks.
- SCAFFOLD's control variates are sent unprotected.

### 4.9 Compression (owner: Shinjan)

- **Top-k.** Send only the largest 10% of values as (index, value) pairs.
- **Quantisation.** QSGD-style 8-bit stochastic rounding, which is unbiased on average.
- **Error feedback.** What was not sent is remembered and added to the next update, so nothing is lost permanently.
- **Adaptive frequency (LAG-style).** A vehicle skips an upload if its update is less than 0.5× the fleet's average norm, or if its signal is weak (< 5 dB) and the update is below average. It never skips more than 2 rounds in a row.

---

## 5. Results: the numbers to know by heart

All numbers are the mean ± std over 5 seeds. The headline metric is **accuracy averaged over the last 5 rounds**.

### Attacks (30% malicious): the main result

| Attack | FedAvg | Median | Krum | **TrustFed-IoV** |
|---|---|---|---|---|
| None | 0.775 | 0.755 | 0.776 | 0.771 |
| Label flip | 0.637 | 0.639 | 0.683 | **0.776** |
| **Sign flip** | 0.313 | 0.314 | 0.347 | **0.779** |
| Gaussian | 0.736 | 0.726 | 0.753 | **0.784** |
| Scaling | 0.757 | 0.756 | **0.784** | 0.775 |
| Free rider | 0.684 | 0.649 | 0.737 | **0.770** |

- **Resilience** (accuracy under attack ÷ clean accuracy): TrustFed-IoV is **0.98–1.00** for every attack. The baselines fall as low as 0.40.
- **Detection:** precision 0.91–0.96 (honest vehicles are rarely excluded), recall 0.65–0.78.
- **Label-flip poisoning success** (test samples pushed to the attacker's label): 0.056 for us against 0.20–0.23 for the baselines.
- **Why Median and Krum fail under sign flip:** they assume attackers are a minority in *every* group. With 2 edges and about 10 vehicles per round, a single edge often has an attacker majority. Our trust *remembers* across rounds.
- **Scaling is not detected (0 precision, 0 recall).** That is fine: the direction is honest, and median-norm clipping removes the excess size. The attack is neutralised without detection.

### Other suites

| Topic | Key result |
|---|---|
| FL algorithms | **FedDyn is best: 0.809**, reaching 80% in 13.6 rounds against about 26 for FedAvg. SCAFFOLD is weakest (0.760) and doubles the upload. |
| Compression | Top-k + quantisation + adaptive: upload falls from **24.7 → 2.2 MB (11.3×)** with no accuracy loss (0.772 vs 0.771). |
| Secure aggregation | Free in accuracy (0.774), with 29% less upload. |
| Differential privacy | Accuracy falls as noise grows. SA+DP beats local DP at the same ε (0.759 vs 0.710 at ε = 3010). At σ = 1, ε = 40 and accuracy is only 0.398. |
| MIA AUC | About 0.5 everywhere, even without protection: the models do not overfit. This is not proof of privacy. |
| Selection | Mobility-aware selection raises V2I delivery from **0.860 → 0.908**. Energy-aware selection keeps 26.0 operational vehicles against 24.2 for random (a modest effect). |
| Hierarchy | Flat ≈ hierarchical (0.785 vs 0.771). **Two edge rounds: 0.822, the best overall**, but with 1.8× traffic, 2× latency and fewer vehicles left operational. |
| Models | **1D-CNN is the best trade-off:** 0.788 accuracy with 4.6× less traffic and 44% less energy than the MLP. The LSTM is weak (0.642). |
| XGBoost | 0.931 centralised, 0.901 federated bagging. This shows the task allows more than 90%, but it uses hand-made features and skips the whole security pipeline. |

---

## 6. Limitations: know these and state them confidently

1. **Simulated data and network.** The results support *relative* comparisons, not real-world absolute numbers.
2. **Small scale** (40 vehicles, 5 seeds). Many clean-accuracy differences are within one standard deviation, and the report says so.
3. **Large ε.** Meaningful DP (single-digit ε) needs far more participants per round.
4. **Non-adaptive attacks only.** An attacker who knows our trust model (stays just above the threshold, colludes, plants backdoors) is not evaluated.
5. **Secure-aggregation simplifications** (section 4.8).
6. **Detection recall is moderate** (about two-thirds within 30 rounds). Trust decays slowly by design, but accuracy is still protected because bad updates get zero weight immediately.
7. The constant-velocity predictor matched the GRU, probably because grid mobility is very regular.

---

## 7. Running the project

```bash
# setup
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# tests (137)
pytest -q

# a 3-round sanity run
trustfed run --config configs/smoke.yaml

# the full framework, with plots
trustfed run --config configs/default.yaml --plot

# try an attack
trustfed run -c configs/default.yaml --set security.attack=sign_flip security.malicious_frac=0.3

# compare FedAvg vs TrustFed under label flipping
trustfed compare --configs configs/attack_label_flip_fedavg.yaml configs/attack_label_flip_trustfed.yaml --out results/label_flip

# reproduce all benchmarks (slow)
python experiments/run_benchmarks.py --suite all --seeds 42 43 44 45 46 --jobs 6 --out results/paper

# rebuild the report
cd paper && make figures docx
```

Every run writes `metrics.csv` (per round), `trust.csv`, `summary.json` and `config.yaml` to its output folder.

**A good live demo (about 1 minute):** run the label-flip compare command above and show that FedAvg's accuracy drops while TrustFed-IoV's does not.

---

## 8. Code map

| Folder | Contents | Owner |
|---|---|---|
| `trustfed/sim/` | mobility, channel, energy, network (packets/ARQ/relaying), mobility predictor | Vivek |
| `trustfed/data/` | synthetic dataset, Dirichlet partitioning | Shinjan |
| `trustfed/models/` | MLP, CNN, LSTM, Transformer, XGBoost | Shinjan |
| `trustfed/fl/` | local training and server rules for the 5 algorithms | Shinjan |
| `trustfed/security/trust.py` | trust model | Ayushman |
| `trustfed/security/energy_aware.py`, `selection.py` | energy score, client selection | Vivek |
| `trustfed/security/attacks.py`, `aggregation.py` | attacks, robust and trust-weighted aggregation | Anwesha |
| `trustfed/security/privacy.py` | secure aggregation, Shamir, DP, RDP accountant | Srija |
| `trustfed/security/compression.py` | top-k, quantisation, error feedback, adaptive frequency | Shinjan |
| `trustfed/core/` | RSU / edge / cloud tiers, experiment runner | Ayushman |
| `trustfed/eval/` | metrics, plots | all |
| `configs/` | YAML experiment configurations | all |
| `experiments/` | benchmark and trust-plot scripts | Ayushman |
| `tests/` | 137 tests | all |
| `paper/` | report source and build tools | all |

**Report ownership:** Ayushman takes Ch 1, 2, 6 and the Ch 4 overview, trust and implementation sections. The rest follows the code split above: each person takes their topic's part of the Ch 3 literature review, the Ch 4 method section and the Ch 5 results. Shinjan also takes Ch 7.

---

## 9. Viva questions and answers

**Q: Why federated learning instead of uploading the data?**
Privacy (location traces and driving style identify people), bandwidth (raw sensor data is far larger than a model update) and latency.

**Q: What is new in your work compared with FLTrust?**
FLTrust scores each update in isolation, every round, and needs to see every update in plaintext. We keep *persistent* multi-factor trust that includes network behaviour and mobility, use it for both selection and aggregation, and compute it from sketches so that it works *inside* secure aggregation.

**Q: How can the edge compute trust if secure aggregation hides the updates?**
Through the two-phase protocol. Phase 1 uploads a 128-dimensional random projection, which preserves angles and lengths approximately (Johnson–Lindenstrauss). Trust and clipping are computed from it. Phase 2 uploads the masked, pre-weighted update.

**Q: Couldn't an attacker send an honest sketch and a poisoned update?**
Yes. That is a stated limitation. Fixing it needs commitments or zero-knowledge proofs that bind the sketch to the masked update, which we list as future work.

**Q: Why does trust fall faster than it rises?**
To stop on-off attacks, where an attacker behaves well to build trust and then attacks. Falling memory is 0.36 and rising memory is 0.6.

**Q: What is the quality gate, and why is it needed?**
Trust is multiplied by `min(1, q/0.15)`. Without it, a malicious vehicle with perfect packet forwarding and uploads could keep high trust despite poisoned updates.

**Q: Why did Krum and the median fail under sign flipping?**
They assume an honest majority in every aggregation group. With hierarchy and partial participation, each edge sees only a handful of vehicles, so with 30% attackers some groups have an attacker majority. Our trust accumulates evidence across rounds, and the root reference does not depend on a majority.

**Q: Why is the scaling attack never detected?**
It multiplies an *honest* update, so the direction is correct. Median-norm clipping removes the extra size and accuracy is unaffected (resilience 0.99). It is neutralised, not detected. A scaled *poisoned* update would be a harder test.

**Q: Detection recall is only about 0.7. Isn't that weak?**
Recall counts attackers below the 0.35 threshold at the end of 30 rounds. Trust declines slowly on purpose (high precision, so honest vehicles are not excluded). Accuracy is still protected because any update pointing away from the reference gets weight 0 *immediately*, whatever the sender's trust. Detection and neutralisation are separate effects.

**Q: Your ε values are huge (40 to 12 000). Is your DP meaningless?**
In this 40-vehicle scenario, yes: single-digit ε would need so much noise that the model cannot learn. ε shrinks with more participants per round. The experiments quantify the accuracy cost of DP, and show that distributed DP with secure aggregation is clearly better than local DP at the same ε.

**Q: Why is the membership-inference AUC 0.5 even without privacy?**
The small models trained for 30 rounds on noisy data do not overfit, so a loss-threshold attack has nothing to exploit. That is not proof of privacy; stronger attacks might succeed.

**Q: Why a synthetic dataset?**
No public dataset has driving-behaviour labels together with the mobility and network conditions of the same vehicles. The generator uses physical processes (acceleration, lane keeping, car following) with class overlap and noise so that the task is non-trivial. XGBoost reaches 93%, so it is learnable but not trivial.

**Q: Why the Dirichlet partition with α = 0.5?**
It is the standard way to create non-IID client data (Hsu et al. 2019). With α = 0.5, each vehicle sees a strongly skewed class mix, as real drivers would.

**Q: Why is FedDyn the best?**
Its dynamic regulariser corrects each vehicle's drift towards its skewed local optimum, which is exactly the problem Dirichlet non-IID data creates. It reaches 80% in about half the rounds, with no extra communication.

**Q: Why is SCAFFOLD the worst?**
Its control variates need many local steps and stable participation to estimate well. We train for 1 epoch with partial, trust-filtered participation, so the estimates are noisy. It also doubles the upload.

**Q: Does the hierarchy hurt accuracy?**
No. Flat and hierarchical are within one standard deviation. The edge layer enables per-region trust and secure aggregation and reduces load on the cloud. Two edge rounds per cloud round give the best accuracy (0.822) but cost 1.8× traffic and 2× latency.

**Q: How did compression not lose accuracy?**
Error feedback: whatever is not sent is kept and added to the next update, so information is delayed, not lost.

**Q: How do you know the results are not luck?**
Five seeds with mean ± std, and we call differences within one standard deviation indistinguishable. Runs are bit-for-bit reproducible: same seed and same versions give identical results. Everything is committed, including `environment.json`.

**Q: What would you do next?**
Real data and traffic simulators (for example SUMO with a network simulator), finite-field secure aggregation with sketch-consistency proofs, adaptive attackers, larger fleets for meaningful DP, learned trust weights, and deployment on real on-board hardware.

**Q: Which result are you proudest of?**
Sign flip: every standard defence collapses to about 31–35%, and TrustFed-IoV keeps 77.9%, the same as with no attack at all.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| IoV / VANET | Internet of Vehicles / vehicular ad hoc network |
| V2I / V2V | Vehicle-to-infrastructure / vehicle-to-vehicle communication |
| RSU | Road-side unit, the radio access point beside the road |
| OBU | On-board unit, the vehicle's computer |
| Non-IID | Clients' data distributions differ |
| Byzantine | A participant that can behave arbitrarily or maliciously |
| Root dataset | A small clean dataset at the cloud used to make the reference update |
| EMA | Exponential moving average |
| Beta reputation | Score `(successes+1)/(total+2)` |
| JL sketch | Random projection that approximately keeps lengths and angles |
| Shamir secret sharing | Split a secret into n shares; any t of them rebuild it |
| DP, ε, δ | Differential privacy; a smaller ε means stronger privacy |
| RDP | Rényi DP, a tighter way to add up privacy loss over rounds |
| MIA | Membership-inference attack: "was this sample in training?" |
| PDR | Packet delivery ratio |
| HND / FND | Half nodes dead / first node dead (lifetime metrics) |
| Last-5 accuracy | Mean test accuracy over the final 5 rounds |
| Resilience | Accuracy under attack ÷ clean accuracy |
