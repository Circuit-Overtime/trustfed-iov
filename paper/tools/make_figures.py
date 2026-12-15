"""Generate the report's figures in paper/figures/.

* Block diagrams are drawn with Graphviz (``dot``) from the specs below.
* Result plots are copied from ``results/paper`` (the committed 5-seed benchmarks).

Usage::

    python paper/tools/make_figures.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent
OUT = PAPER / "figures"

NODE = 'node [shape=box, style="rounded,filled", fillcolor="#F2F2F2", color="#404040", fontname="Times-Roman", fontsize=13, margin="0.18,0.08"];'
EDGE = 'edge [color="#404040", fontname="Times-Roman", fontsize=11, arrowsize=0.7];'

DIAGRAMS = {
    "architecture": f"""
digraph G {{
  rankdir=BT; nodesep=0.35; ranksep=0.55; dpi=200; {NODE} {EDGE}
  subgraph cluster_v {{ label="Vehicle layer"; fontname="Times-Bold"; color="#999999"; style=dashed;
    v1 [label="Vehicle 1\\nlocal data · local training\\nDP · compression"];
    v2 [label="Vehicle 2\\n…"];
    v3 [label="Vehicle n\\nlocal data · local training\\nDP · compression"]; }}
  subgraph cluster_r {{ label="RSU layer"; fontname="Times-Bold"; color="#999999"; style=dashed;
    r1 [label="RSU group\\nsecure-aggregation masks\\nShamir shares"];
    r2 [label="RSU group\\nsecure-aggregation masks\\nShamir shares"]; }}
  subgraph cluster_e {{ label="Edge layer"; fontname="Times-Bold"; color="#999999"; style=dashed;
    e1 [label="Edge server 1\\ntrust update · energy estimation\\ntrust-weighted aggregation"];
    e2 [label="Edge server 2\\ntrust update · energy estimation\\ntrust-weighted aggregation"]; }}
  c [label="Cloud server\\nglobal aggregation (FedAvg · FedProx · FedNova · FedDyn · SCAFFOLD)\\nroot dataset · evaluation", fillcolor="#E0E0E0"];
  v1 -> r1 [label=" masked update"]; v2 -> r1; v3 -> r2 [label=" masked update"];
  r1 -> e1; r2 -> e2;
  e1 -> c [label=" regional model"]; e2 -> c [label=" regional model"];
  c -> e1 [style=dashed, label=" global model"]; c -> e2 [style=dashed];
}}""",
    "pipeline": f"""
digraph G {{
  rankdir=TB; nodesep=0.35; ranksep=0.45; dpi=200; {NODE} {EDGE}
  a [label="1. Vehicle layer"]; b [label="2. Trust evaluation"]; c [label="3. Energy estimation"];
  d [label="4. Client selection"]; e [label="5. Local training"];
  f [label="6. Secure aggregation"]; g [label="7. Edge server"]; h [label="8. Global aggregation"];
  i [label="9. Cloud", fillcolor="#E0E0E0"];
  {{ rank=same; a -> b -> c -> d -> e; }}
  {{ rank=same; f -> g -> h -> i; }}
  e -> f [constraint=false];
  a -> f [style=invis]; b -> g [style=invis]; c -> h [style=invis]; d -> i [style=invis];
}}""",
    "trust": f"""
digraph G {{
  rankdir=TB; nodesep=0.2; ranksep=0.4; dpi=200; {NODE} {EDGE}
  f1 [label="Packet forwarding\\n(beta reputation)"];
  f2 [label="Model quality\\nReLU(cos(Δᵢ, Δ_ref)) · magnitude"];
  f3 [label="Communication\\nreliability"];
  f4 [label="Mobility stability\\n(predicted dwell time)"];
  f5 [label="Historical\\nparticipation"];
  s [label="Weighted sum  Σ λₖ fₖ"];
  g [label="Quality gate  × min(1, qᵢ / q_crit)"];
  m [label="Asymmetric EMA (fast down, slow up)"];
  t [label="Trust Tᵢ → selection threshold and aggregation weight", fillcolor="#E0E0E0"];
  f1 -> s; f2 -> s; f3 -> s; f4 -> s; f5 -> s;
  s -> g -> m -> t;
  f2 -> g [style=dashed, constraint=false];
}}""",
    "secure_aggregation": f"""
digraph G {{
  rankdir=TB; nodesep=0.3; ranksep=0.35; dpi=200; {NODE} {EDGE}
  k [label="Key agreement between vehicles of an RSU group\\nsecret keys Shamir-shared (t-out-of-n)"];
  p1 [label="Phase 1: each vehicle uploads a 128-dim\\nrandom projection (JL sketch) of its update"];
  q [label="Edge: quality, norms and trust from sketches\\n→ weight wᵢ and clipping scale sᵢ per vehicle"];
  p2 [label="Phase 2: vehicle uploads mask(wᵢ · sᵢ · Δᵢ)\\npairwise masks cancel in the sum"];
  d [label="Dropped vehicles: survivors reveal shares\\n→ edge removes the dangling masks"];
  r [label="Edge releases only the group sum\\n(at least 3 surviving members)", fillcolor="#E0E0E0"];
  k -> p1 -> q -> p2 -> d -> r;
}}""",
}

# (destination name, source under results/paper)
COPIES = [
    ("algorithms_accuracy.png", "algorithms/accuracy.png"),
    ("attack_panels.png", "attacks/attack_panels.png"),
    ("attack_resilience.png", "attacks/attack_resilience.png"),
    ("trust_evolution.png", "attacks/trust_evolution.png"),
    ("compression_communication.png", "compression/communication.png"),
    ("privacy_accuracy.png", "privacy/accuracy.png"),
    ("selection_alive.png", "selection/alive.png"),
    ("hierarchy_accuracy.png", "hierarchy/accuracy.png"),
    ("models_accuracy.png", "models/accuracy.png"),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, spec in DIAGRAMS.items():
        dst = OUT / f"{name}.png"
        subprocess.run(["dot", "-Tpng", "-o", str(dst)], input=spec.encode(), check=True)
        print(f"drew   {dst.relative_to(REPO)}")
    for name, src in COPIES:
        s = REPO / "results" / "paper" / src
        shutil.copyfile(s, OUT / name)
        print(f"copied {src} -> paper/figures/{name}")


if __name__ == "__main__":
    main()
