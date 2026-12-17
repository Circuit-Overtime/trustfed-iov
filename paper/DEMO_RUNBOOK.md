# Demo Runbook: TrustFed-IoV (Group 16)

All commands tested on 17 Dec 2026. CPU only, offline, each under 15 s.

## 1. Night before

- [ ] Laptop and charger; HDMI / USB-C adapter.
- [ ] Copy to pen drive and phone/Drive: `paper/build/slides/TrustFed-IoV.pptx`, `TrustFed-IoV.pdf`, `paper/build/report.pdf`.
- [ ] Rehearse once with a timer.

## 2. Setup (30 min before)

Terminal with large font:

```bash
cd ~/vanet_adhoc_framework
source .venv/bin/activate
trustfed --help                                    # shows run, compare, plot
python -m pytest -q                                # optional: 137 passed, ~20 s
rm -rf results/demo
trustfed run -c configs/smoke.yaml -o results/demo/smoke   # warm-up, ~5 s, acc ~0.29 (3 rounds only)
```

Keep open:
1. Slides: `paper/build/slides/TrustFed-IoV.pptx` (or the PDF).
2. File manager on `results/demo/`.
3. Backup charts: `results/paper/attacks/attack_panels.png`, `trust_evolution.png`.

## 3. Timeline

| Time | Slides | Speaker |
|---|---|---|
| 0:00 – 0:03 | 1–3: title, contents, introduction | Ayushman |
| 0:03 – 0:06 | 4–6: literature review, gaps, objectives | Anwesha |
| 0:06 – 0:09 | 7–8: architecture, one round | Vivek |
| 0:09 – 0:11 | 9: trust model | Ayushman |
| 0:11 – 0:12 | 10: selection and aggregation | Vivek |
| 0:12 – 0:14 | 11: privacy | Srija |
| 0:14 – 0:15 | 12: compression and setup | Shinjan |
| 0:15 – 0:17 | 13: attack results | Anwesha |
| 0:17 – 0:18 | 14: why it works | Ayushman |
| 0:18 – 0:19 | 15: algorithms and compression | Shinjan |
| 0:19 – 0:20 | 16: privacy, selection, hierarchy | Srija |
| 0:20 – 0:27 | Live demo A and B | Ayushman runs; narrates A, Anwesha narrates B |
| 0:27 – 0:29 | 17: conclusion / future scope; 18–19 | Ayushman / Shinjan |
| 0:29 – end | Questions, each for their own part | all |

Short on time: Demo A only.

## 4. Demo A: sign flip (3–4 min)

Say: 30% of 40 vehicles send their update reversed ×5. Same vehicles, same seed, trained with FedAvg and with TrustFed-IoV.

```bash
trustfed compare --configs configs/attack_sign_flip_fedavg.yaml configs/attack_sign_flip_trustfed.yaml --out results/demo/sign_flip
```

Point at the last TrustFed line:

```
round  30/30 acc=0.7963 ... mal_rcv=0 ... trust(h/m)=0.66/0.36
```

- `trust(h/m)=0.66/0.36`: honest trust up from 0.5 to 0.66, malicious down to 0.36.
- `mal_rcv=0`: no malicious update received that round.

Expected:

| Variant | Acc | Acc (last 5) |
|---|---|---|
| attack_sign_flip_fedavg | 0.2500 | 0.2500 |
| attack_sign_flip_trustfed | 0.7963 | 0.7913 |

Say: FedAvg is at 0.25 = random guessing over 4 classes. TrustFed-IoV is at ~0.79, same as no attack.

Open from `results/demo/sign_flip/`:
- `accuracy.png`: FedAvg flat at 0.25, TrustFed rises to ~0.8.
- `trust.png`: honest and malicious trust separate within ~10 rounds.

Say: trust is built across rounds; Median and Krum have no memory and also fail here (0.31–0.35, slide 13).

## 5. Demo B: label flip (2–3 min)

Say: attackers train honestly on wrong labels; update size looks normal, the poison is in the direction.

```bash
trustfed compare -q --configs configs/attack_label_flip_fedavg.yaml configs/attack_label_flip_trustfed.yaml --out results/demo/label_flip
```

Expected:

| Variant | Acc | Acc (last 5) | ASR |
|---|---|---|---|
| attack_label_flip_fedavg | 0.5029 | 0.6545 | 0.245 |
| attack_label_flip_trustfed | 0.7196 | 0.7639 | 0.067 |

Say: ASR = share of test samples pushed to the attacker's label. FedAvg 25%, TrustFed-IoV 7%. Use Acc (last 5); single rounds fluctuate. Show `results/demo/label_flip/accuracy.png`.

## 6. If something goes wrong

- Numbers slightly different: fine; the gap matters.
- `trustfed: command not found`: run `source .venv/bin/activate`, or use `.venv/bin/trustfed`.
- Anything else: don't debug. Show `results/paper/attacks/attack_panels.png` and `trust_evolution.png` (5-seed results, slide 14).

Ignore in the table:
- Det. recall on FedAvg rows (trust is logged but not used).
- ASR "-" for sign flip (only defined for label flip).
- Resilience "-" (needs a clean run).

## 7. Extras (only if asked)

| Question | Command | Expected |
|---|---|---|
| Works under secure aggregation? | `trustfed run -q -c configs/default.yaml --set security.attack=sign_flip security.malicious_frac=0.3 privacy.secure_agg=true -o results/demo/secagg` | acc ≈ 0.79 |
| Compression savings? | `trustfed compare -q --configs configs/default.yaml configs/compression_topk_quant.yaml --out results/demo/compression` | total ~48 → ~27 MB, acc ~0.80 vs 0.81 |
| Free riders? | `trustfed run -q -c configs/default.yaml --set security.attack=free_rider security.malicious_frac=0.3 -o results/demo/free_rider --plot` | open `trust.png`: free-rider trust falls |
| Tests / code? | `python -m pytest -q`; open `trustfed/security/` | 137 passed |
| Source of report numbers? | open `results/paper/SUMMARY.md` | 5-seed tables, `environment.json` |

Notes: the compression total includes the uncompressed model download; uploads alone shrink 11.3×. Secure aggregation works because trust is scored on a 128-number sketch.

## 8. Roles

| Person | Slides | Q&A topics |
|---|---|---|
| Ayushman | 1–3, 9, 14, both demos (runs them), 17 (conclusion), 18–19 | trust model, overall design, all code and demo questions |
| Anwesha | 4–6, 13, explains demo B while Ayushman runs it | threat model, 5 attacks, robust and trust-weighted aggregation, literature |
| Vivek | 7, 8, 10 | simulator, mobility predictor, energy score, client selection |
| Srija | 11, 16 | secure aggregation, Shamir, DP, RDP accountant, membership inference |
| Shinjan | 12, 15, 17 (future scope) | dataset, models, 5 FL algorithms, compression |

Speaker notes for every slide are in the PPTX notes pane.

## 9. Numbers

| Claim | Number |
|---|---|
| Sign flip, 30% attackers | TrustFed 0.779; FedAvg 0.313, Median 0.314, Krum 0.347 |
| Resilience, all attacks | 0.98 – 1.00 |
| Label-flip poisoning success | 0.056 vs 0.20 – 0.23 |
| Upload compression | 11.3× |
| Best FL algorithm | FedDyn 0.809, 13.6 rounds to 80% |
