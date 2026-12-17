# Demo day runbook: TrustFed-IoV (Group 16)

Follow this top to bottom. Every command below was dry-run on 17 Dec 2026; the timings and numbers
are from that run. Everything runs on CPU, offline, in under 15 seconds per command.

---

## 1. The night before (15 min)

- [ ] Laptop charged, charger packed, HDMI / USB-C adapter packed.
- [ ] Copy these to a pen drive **and** to your phone/Drive as backup:
      `paper/build/slides/TrustFed-IoV.pptx`, `paper/build/slides/TrustFed-IoV.pdf`, `paper/build/report.pdf`.
- [ ] Do one full rehearsal of section 4 below with a timer.
- [ ] Decide who speaks which slides (suggested split in section 6).

## 2. 30 minutes before (setup)

Open **one terminal**, make the font big (Ctrl + Shift + "+" a few times) so the back row can read it:

```bash
cd ~/vanet_adhoc_framework
source .venv/bin/activate
trustfed --help              # must print: run, compare, plot
python -m pytest -q          # "137 passed" in about 20 s (optional, shows quality)
rm -rf results/demo          # clean slate; results/demo is git-ignored
```

Warm-up run (loads PyTorch once so the live runs are fast):

```bash
trustfed run -c configs/smoke.yaml -o results/demo/smoke
```

Expect 3 rounds, then `done: final acc=0.29...` in about 5 s. Accuracy is low on purpose: this is a
tiny 3-round sanity check, the same one CI runs.

Also open, each in its own window, ready to alt-tab:

1. The slides: `paper/build/slides/TrustFed-IoV.pptx` (or the PDF, or `paper/slides/slides.html` in Firefox, press `p`).
2. A file manager on `results/demo/` (the charts will appear here).
3. The backup charts: `results/paper/attacks/attack_panels.png` and `trust_evolution.png`.

## 3. Timeline of the session

| Time | What | Who |
|---|---|---|
| 0:00 – 0:03 | Slides 1–3: title, contents, introduction | Ayushman |
| 0:03 – 0:06 | Slides 4–6: literature review, gaps, objectives | Anwesha |
| 0:06 – 0:09 | Slides 7–8: architecture, one round | Vivek |
| 0:09 – 0:11 | Slide 9: trust model | Ayushman |
| 0:11 – 0:12 | Slide 10: selection and aggregation | Vivek |
| 0:12 – 0:14 | Slide 11: privacy | Srija |
| 0:14 – 0:15 | Slide 12: compression and setup | Shinjan |
| 0:15 – 0:17 | Slide 13: attack results | Anwesha |
| 0:17 – 0:18 | Slide 14: why it works | Ayushman |
| 0:18 – 0:19 | Slide 15: algorithms and compression | Shinjan |
| 0:19 – 0:20 | Slide 16: privacy, selection, hierarchy | Srija |
| 0:20 – 0:27 | **Live demo**: Demo A (sign flip), Demo B (label flip) | Ayushman drives and narrates A; Anwesha narrates B |
| 0:27 – 0:29 | Slide 17: conclusion (Ayushman), future scope (Shinjan); slides 18–19 | Ayushman, Shinjan |
| 0:29 – end | Questions: each person answers for their own part (section 6) | all |

If you are given less time, cut the demo to Demo A only (4 minutes).

## 4. The live demo (7 minutes)

### Demo A: sign-flipping attack, the headline result (3–4 min)

**Say:** "30% of the 40 vehicles are malicious. Each round they send their update reversed and
multiplied by 5, so they push the model the wrong way. We train the same model twice with the same
vehicles and the same seed: once with plain FedAvg, once with TrustFed-IoV."

```bash
trustfed compare --configs configs/attack_sign_flip_fedavg.yaml configs/attack_sign_flip_trustfed.yaml --out results/demo/sign_flip
```

Runs in about 10 s. While the rounds scroll, **point at the end of each TrustFed line**:

```
round  30/30 acc=0.7963 ... mal_rcv=0 ... trust(h/m)=0.66/0.36
```

- `trust(h/m)=0.66/0.36`: honest vehicles' mean trust rose from 0.5 to about 0.66; malicious vehicles' fell to about 0.36.
- `mal_rcv=0`: in most rounds no malicious update was even selected.

The table at the end (expected numbers):

| Variant | Acc | Acc (last 5) |
|---|---|---|
| attack_sign_flip_fedavg | 0.2500 | 0.2500 |
| attack_sign_flip_trustfed | 0.7963 | 0.7913 |

**Say:** "FedAvg is stuck at 0.25. There are 4 driving behaviours, so 0.25 is random guessing: the
attack destroyed it. TrustFed-IoV reaches about 0.79, the same as with no attack at all."

Then open the two charts from `results/demo/sign_flip/`:

- `accuracy.png`: the blue FedAvg line is flat at 0.25, the red TrustFed line climbs to about 0.8.
- `trust.png`: the solid honest line rises and the dashed malicious line sinks, so the two groups separate within about 10 rounds.

**Say:** "Trust is built from evidence across rounds, so one bad round cannot hide. That memory is
what median and Krum don't have, and why they also fail here (slide 13: about 0.31 to 0.35)."

### Demo B: label-flipping attack, the subtle one (2–3 min)

**Say:** "Now a sneakier attack: the malicious vehicles train honestly, but on wrong labels. Their
updates look normal in size, so the poison is hidden in the direction. This is also the command on our last slide."

```bash
trustfed compare -q --configs configs/attack_label_flip_fedavg.yaml configs/attack_label_flip_trustfed.yaml --out results/demo/label_flip
```

`-q` hides the per-round lines; about 10 s. Expected:

| Variant | Acc | Acc (last 5) | ASR |
|---|---|---|---|
| attack_label_flip_fedavg | 0.5029 | 0.6545 | 0.245 |
| attack_label_flip_trustfed | 0.7196 | 0.7639 | 0.067 |

**Say:** "ASR is the poisoning success rate: how often the attacker's target class is pushed to its
wrong label. FedAvg is poisoned about 25% of the time, TrustFed-IoV about 7%. Look at 'Acc (last 5)', the average of the last
5 rounds, because single rounds fluctuate." Show `results/demo/label_flip/accuracy.png`.

### If something goes wrong

- **A number differs a little from this sheet:** fine, it is a stochastic simulation. The gap between FedAvg and TrustFed is what matters.
- **`trustfed: command not found`:** you forgot `source .venv/bin/activate`. Or call it directly: `.venv/bin/trustfed ...`.
- **Anything else fails or the laptop dies:** don't debug live. Say "here are the results from our 5-seed benchmark" and show
  `results/paper/attacks/attack_panels.png` and `trust_evolution.png` (they are also slide 14).

### Columns to ignore in the comparison table

- **Det. recall on FedAvg rows:** FedAvg still computes trust for logging but never uses it, so that number means nothing for FedAvg.
- **ASR "-" for sign flip:** poisoning success is only defined for label flipping (it targets a class).
- **Resilience "-":** needs a clean run to divide by; it is computed in the full benchmark, not in this demo.

## 5. Extras: only if the examiners ask

Each one takes about 10 s.

**"Does it still work with secure aggregation, when the server can't see individual updates?"**

```bash
trustfed run -q -c configs/default.yaml --set security.attack=sign_flip security.malicious_frac=0.3 privacy.secure_agg=true -o results/demo/secagg
```

Expect `final acc≈0.79`. **Say:** "Trust is scored on a 128-number sketch of each update, and the
weights are applied inside the masked sum, so the defence keeps working under secure aggregation."

**"How much bandwidth does compression save?"**

```bash
trustfed compare -q --configs configs/default.yaml configs/compression_topk_quant.yaml --out results/demo/compression
```

Expect total communication to drop from about 48 MB to about 27 MB, with the same accuracy (about 0.80 vs 0.81).
**Say:** "That total includes downloading the global model, which we don't compress. The uploads
alone shrink 11.3 times (slide 15)."

**"What about free riders?"**

```bash
trustfed run -q -c configs/default.yaml --set security.attack=free_rider security.malicious_frac=0.3 -o results/demo/free_rider --plot
```

Show `results/demo/free_rider/trust.png`. Free riders upload near-empty updates, so their model-quality score is about 0, and the quality gate pulls their trust down.

**"Can we see your tests / code?"** Run `python -m pytest -q` (137 tests), and open `trustfed/security/` for the trust code.

**"Where do the numbers in the report come from?"** `results/paper/SUMMARY.md`: every table, averaged over 5 seeds, with the exact environment in `results/paper/environment.json`.

## 6. Who presents what

| Person | Slides | Owns in Q&A (code and report) |
|---|---|---|
| Ayushman | 1–3, 9, 14, demo A, 17 (conclusion), 18–19 | trust model, edge/cloud tiers and runner, benchmarks; overall design |
| Anwesha | 4–6, 13, demo B narration | threat model and the 5 attacks, robust and trust-weighted aggregation, literature |
| Vivek | 7, 8, 10 | simulator (mobility, channel, packets, energy), mobility predictor, energy score, client selection |
| Srija | 11, 16 | secure aggregation, Shamir sharing, differential privacy, RDP accountant, membership inference |
| Shinjan | 12, 15, 17 (future scope) | dataset and models, the 5 FL algorithms, compression |

The speaker notes in the PPTX (notes pane in PowerPoint) give 3–4 sentences for every slide.

## 7. Five numbers to remember

| Claim | Number |
|---|---|
| Sign flip, 30% attackers | TrustFed **0.779** vs FedAvg 0.313, Median 0.314, Krum 0.347 |
| Resilience under every attack | **0.98 – 1.00** of clean accuracy |
| Label-flip poisoning success | **0.056** vs 0.20 – 0.23 for the baselines |
| Upload compression | **11.3×** smaller |
| Best FL algorithm | FedDyn **0.809**, converges in **13.6** rounds |
