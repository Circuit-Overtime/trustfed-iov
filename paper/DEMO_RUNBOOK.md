# Demo Runbook: TrustFed-IoV (Group 16)

Ayushman runs the laptop: all commands and all code. Anwesha explains Demo B while Ayushman runs it.
Solo fallback: if Anwesha is not available, Ayushman says her Demo B lines too; nothing else changes.
All commands re-tested on 17 Dec 2026 (numbers below match exactly). CPU only, offline, each under 15 s.

`[DO]` = what to type or open. `[SAY]` = what to say, word for word.

---

## 1. Night before

- [ ] Laptop and charger; HDMI / USB-C adapter.
- [ ] Copy to pen drive and phone/Drive: `paper/build/slides/TrustFed-IoV.pptx`, `TrustFed-IoV.pdf`, `paper/build/report.pdf`.
- [ ] Run sections 4–6 once end to end with a timer.

## 2. Setup (30 min before)

**Terminal** (font large: Ctrl + Shift + "+" three times):

```bash
cd ~/vanet_adhoc_framework
source .venv/bin/activate
trustfed --help                                            # shows run, compare, plot
python -m pytest -q                                        # 137 passed, ~20 s
rm -rf results/demo
trustfed run -c configs/smoke.yaml -o results/demo/smoke   # warm-up, ~5 s
```

**VS Code**, open these tabs in this order (Ctrl+P, type the path; `:N` jumps to line N):

| Tab | Open with Ctrl+P | Shows |
|---|---|---|
| 1 | `configs/attack_sign_flip_fedavg.yaml` | baseline config |
| 2 | `configs/attack_sign_flip_trustfed.yaml` | our config |
| 3 | `trustfed/security/attacks.py:72` | sign-flip attack |
| 4 | `trustfed/security/trust.py:184` | model-quality score |
| 5 | `trustfed/security/trust.py:112` | quality gate |
| 6 | `trustfed/security/trust.py:160` | asymmetric EMA |
| 7 | `trustfed/core/hierarchy.py:326` | edge scores and updates trust |
| 8 | `trustfed/core/hierarchy.py:254` | zero weight for bad updates |
| 9 | `trustfed/security/aggregation.py:108` | median-norm clipping |

**Other windows:** slides (`paper/build/slides/TrustFed-IoV.pptx`), file manager on `results/demo/`, backup charts `results/paper/attacks/attack_panels.png` and `trust_evolution.png`.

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
| 0:20 – 0:28 | Live demo (sections 4–6) | Ayushman; Anwesha explains Demo B |
| 0:28 – 0:30 | 17: conclusion / future scope; 18–19 | Ayushman / Shinjan |
| 0:30 – end | Questions, each for their own part | all |

Short on time: do section 4 only, skip the code tour and Demo B.

---

## 4. Demo A: sign-flip attack (3 min)

**Step 1. Show the two configs.**

[DO] Tab 1 (`configs/attack_sign_flip_fedavg.yaml`), then tab 2 (`configs/attack_sign_flip_trustfed.yaml`).

[SAY] "These are the two runs. Both have 40 vehicles, and 30% of them are malicious. The attack is sign flipping: each attacker trains normally, then sends its update reversed and multiplied by five. The first config is plain federated averaging with random selection. The second is our framework. Same vehicles, same data, same seed. The only difference is the defence."

**Step 2. Run it.**

[DO]
```bash
trustfed compare --configs configs/attack_sign_flip_fedavg.yaml configs/attack_sign_flip_trustfed.yaml --out results/demo/sign_flip
```

[SAY] while it runs (~10 s): "Each line is one training round. First the FedAvg run, then ours."

[DO] When the TrustFed lines scroll, point at the end of the last one:
```
round  30/30 acc=0.7963 ... mal_rcv=0 ... trust(h/m)=0.66/0.36
```

[SAY] "acc is the test accuracy. trust h over m is the average trust of honest and malicious vehicles. Both started at 0.5. Honest vehicles went up to 0.66, malicious ones went down to 0.36. mal_rcv is how many malicious updates the edges received in this round: zero here, and zero or one in most rounds, because low-trust vehicles are rarely selected. Any attacker update that does get through has zero weight, as I'll show in the code."

**Step 3. Read the table.**

Expected:

| Variant | Acc | Acc (last 5) |
|---|---|---|
| attack_sign_flip_fedavg | 0.2500 | 0.2500 |
| attack_sign_flip_trustfed | 0.7963 | 0.7913 |

[SAY] "FedAvg ends at 0.25. There are four driving behaviours, so 0.25 is random guessing: the attack destroyed the model. Our framework ends at 0.79, the same accuracy as with no attack at all."

**Step 4. Show the charts.**

[DO] Open `results/demo/sign_flip/accuracy.png`.

[SAY] "Blue is FedAvg: flat at 0.25 from the start. Red is TrustFed-IoV: it learns normally."

[DO] Open `results/demo/sign_flip/trust.png`.

[SAY] "Solid line is honest vehicles, dashed is malicious. They start together at 0.5 and separate within about ten rounds. Median and Krum fail on this attack too, at 0.31 to 0.35, because they judge each round from scratch. Our trust remembers."

## 5. Code tour (2 min)

[SAY] "Here is where this happens in the code."

| Step | [DO] | [SAY] |
|---|---|---|
| 1 | Tab 3: `trustfed/security/attacks.py:72` | "This is the attack. A malicious vehicle returns minus five times its real update." |
| 2 | Tab 4: `trustfed/security/trust.py:184`, scroll to lines 227 and 236 | "This is how the edge scores an update. The cloud trains a reference update on 200 clean samples. Line 227: we take the cosine between the vehicle's update and the reference, and ReLU sets anything negative to zero. A reversed update points the opposite way, so it scores zero. Line 236 penalises updates more than twice as large or small as the others." |
| 3 | Tab 5: `trustfed/security/trust.py:112` (line 117) | "Trust combines five factors: model quality with weight 0.4, and forwarding, upload reliability, mobility and participation with 0.15 each. Line 117 is the quality gate: the whole score is multiplied by quality over 0.15. If quality is zero, trust goes to zero, however well the vehicle forwards packets." |
| 4 | Tab 6: `trustfed/security/trust.py:160` | "Line 160: trust moves with memory 0.6 when it rises and 0.36 when it falls. So trust is lost faster than it is gained, which stops attackers who behave well for a while and then attack." |
| 5 | Tab 7: `trustfed/core/hierarchy.py:326` | "This is the edge server. It computes quality for every received update, line 326, and updates each vehicle's trust right below." |
| 6 | Tab 8: `trustfed/core/hierarchy.py:254` | "Here the aggregation weight is 0.5 trust plus 0.2 energy plus 0.3 data quality. Line 254: any update with zero quality gets zero weight immediately, even before the sender's trust has dropped." |
| 7 | Tab 9: `trustfed/security/aggregation.py:108` | "Every update is also clipped to the median size of the group, so an oversized update cannot dominate." |

## 6. Demo B: label-flip attack (2 min)

**Step 1.** [SAY] (Anwesha) "Now a harder attack. Here the malicious vehicles don't touch their update. They flip the labels in their own data and train honestly on the wrong labels. Their updates look normal in size, so the poison is only in the direction."

[DO] (Ayushman) Open `trustfed/security/attacks.py:62`.

[SAY] (Anwesha) "This line is the attack: every label y becomes 3 minus y, so normal becomes distracted and aggressive becomes drowsy."

**Step 2.** [DO] (Ayushman)
```bash
trustfed compare -q --configs configs/attack_label_flip_fedavg.yaml configs/attack_label_flip_trustfed.yaml --out results/demo/label_flip
```

[SAY] (Anwesha, while it runs, ~10 s) "Same setup: 30% attackers, FedAvg against our framework."

Expected:

| Variant | Acc | Acc (last 5) | ASR |
|---|---|---|---|
| attack_label_flip_fedavg | 0.5029 | 0.6545 | 0.245 |
| attack_label_flip_trustfed | 0.7196 | 0.7639 | 0.067 |

**Step 3.** [SAY] (Anwesha) "We read Acc last 5, the average of the last five rounds, because single rounds go up and down. FedAvg reaches 0.65, ours 0.76. ASR is the attack success rate: how many test samples the model now puts in the attacker's wrong class. For FedAvg it is 24.5%. For us it is 6.7%, almost four times lower."

[DO] (Ayushman) Open `results/demo/label_flip/accuracy.png`.

[SAY] (Anwesha) "Our line stays above FedAvg for the whole run."

[SAY] (Ayushman, to close) "That's the demo. All results in the report are averaged over five seeds, and everything is reproducible from the repository."

---

## 7. If something goes wrong

| Problem | Do |
|---|---|
| Numbers slightly different | Continue; the gap is what matters. |
| `trustfed: command not found` | `source .venv/bin/activate`, or use `.venv/bin/trustfed ...` |
| Anything else / laptop dies | Don't debug. Open `results/paper/attacks/attack_panels.png` and `trust_evolution.png` (slide 14). Say: "These are the same experiments over five seeds." |

Columns to ignore in the comparison table:
- Det. recall on FedAvg rows: trust is logged but not used by FedAvg.
- ASR "-" for sign flip: only defined for label flip.
- Resilience "-": needs a clean run.

## 8. Extras (only if asked)

| Question | [DO] | Expected | [SAY] |
|---|---|---|---|
| Does it work under secure aggregation? | `trustfed run -q -c configs/default.yaml --set security.attack=sign_flip security.malicious_frac=0.3 privacy.secure_agg=true -o results/demo/secagg` | acc ≈ 0.79 | "The edge never sees an update. It scores a 128-number sketch of it, and the vehicle uploads the update already weighted and masked." Code: `trustfed/core/hierarchy.py:320` (sketch), `trustfed/security/privacy.py:260` (mask). |
| How much does compression save? | `trustfed compare -q --configs configs/default.yaml configs/compression_topk_quant.yaml --out results/demo/compression` | total ~48 → ~27 MB, acc ~0.80 vs 0.81 | "This total includes the model download, which is not compressed. Uploads alone shrink 11.3 times." Code: `trustfed/security/compression.py:73`. |
| What about free riders? | `trustfed run -q -c configs/default.yaml --set security.attack=free_rider security.malicious_frac=0.3 -o results/demo/free_rider --plot`, open `results/demo/free_rider/trust.png` | free-rider trust falls | "They send near-empty updates. The size check in the quality score gives them almost zero, and the gate pulls their trust down." Code: `trustfed/security/trust.py:236`. |
| How is selection done? | Open `trustfed/security/selection.py:78` | – | "Score is 0.5 trust, 0.2 energy, 0.2 predicted stability. Below 0.35 trust is excluded, 10% of slots are random." |
| Where is one round? | Open `trustfed/core/runner.py:387` | – | "This function is one round: selection at 419, the cloud reference at 453, edge aggregation at 512, forgiveness at 549, cloud aggregation at 562." |
| Are there tests? | `python -m pytest -q` | 137 passed | "137 tests run on every push in GitHub Actions." |
| Where do the report numbers come from? | Open `results/paper/SUMMARY.md` | – | "Every table, five seeds, with the exact software versions in environment.json." |

## 9. Code locations

| What | File:line |
|---|---|
| One round (main loop) | `trustfed/core/runner.py:387` |
| Attack applied to a malicious update | `trustfed/core/runner.py:373` |
| Client selection call | `trustfed/core/runner.py:419` |
| Cloud reference update | `trustfed/core/hierarchy.py:501` |
| Edge: sketch, quality, trust update | `trustfed/core/hierarchy.py:320`, `:326`, `:330` |
| Edge: norm bound | `trustfed/core/hierarchy.py:341` |
| Edge: aggregation weights + zero-weight gate | `trustfed/core/hierarchy.py:232`, `:254` |
| Forgiveness | `trustfed/core/runner.py:549` |
| Attacks | `trustfed/security/attacks.py:58` (label flip 62, sign flip 72) |
| Model-quality score | `trustfed/security/trust.py:184` (ReLU 227, size penalty 236) |
| Quality gate | `trustfed/security/trust.py:117` |
| Asymmetric EMA | `trustfed/security/trust.py:160` |
| Trust factor weights (defaults) | `trustfed/config.py:113` |
| α, β, γ, threshold, EMA | `trustfed/config.py:108` |
| Trust-weighted aggregation | `trustfed/security/aggregation.py:30` |
| Median-norm clipping | `trustfed/security/aggregation.py:108` |
| Energy score | `trustfed/security/energy_aware.py:22` |
| Selection score | `trustfed/security/selection.py:78` |
| Secure aggregation, Shamir | `trustfed/security/privacy.py:202`, `:158` |
| DP clip and noise | `trustfed/security/privacy.py:55` |
| Compression | `trustfed/security/compression.py:73` |
| Demo configs | `configs/attack_sign_flip_*.yaml`, `configs/attack_label_flip_*.yaml` |

## 10. Roles

| Person | Slides | Q&A topics |
|---|---|---|
| Ayushman | 1–3, 9, 14, demo and code, 17 (conclusion), 18–19 | trust model, overall design, all code and demo questions |
| Anwesha | 4–6, 13, explains Demo B | threat model, 5 attacks, robust and trust-weighted aggregation, literature |
| Vivek | 7, 8, 10 | simulator, mobility predictor, energy score, client selection |
| Srija | 11, 16 | secure aggregation, Shamir, DP, RDP accountant, membership inference |
| Shinjan | 12, 15, 17 (future scope) | dataset, models, 5 FL algorithms, compression |

## 11. Numbers

| Claim | Number |
|---|---|
| Sign flip, 30% attackers | TrustFed 0.779; FedAvg 0.313, Median 0.314, Krum 0.347 |
| Resilience, all attacks | 0.98 – 1.00 |
| Label-flip poisoning success | 0.056 vs 0.20 – 0.23 |
| Upload compression | 11.3× |
| Best FL algorithm | FedDyn 0.809, 13.6 rounds to 80% |
