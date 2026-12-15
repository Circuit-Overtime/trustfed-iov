"""Plot the trust of honest vs. malicious vehicles under every attack (mean ± std over seeds).

Reads the per-round ``metrics.csv`` files written by ``run_benchmarks.py`` for the
TrustFed-IoV variants of the attacks suite and writes ``trust_evolution.png``::

    python experiments/plot_trust.py --results results/paper/attacks
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ATTACKS = [
    ("label_flip", "label flip"),
    ("sign_flip", "sign flip"),
    ("gaussian", "Gaussian noise"),
    ("scaling", "scaling"),
    ("free_rider", "free rider"),
]


def _curves(variant_dir: Path, column: str) -> np.ndarray:
    runs = sorted(variant_dir.glob("seed*/metrics.csv")) or [variant_dir / "metrics.csv"]
    out = []
    for f in runs:
        with open(f) as fh:
            out.append([float(r[column]) for r in csv.DictReader(fh)])
    n = min(len(c) for c in out)
    return np.array([c[:n] for c in out])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/paper/attacks")
    ap.add_argument("--threshold", type=float, default=0.35, help="trust threshold to draw")
    args = ap.parse_args()
    root = Path(args.results)
    fig, axes = plt.subplots(1, len(ATTACKS), figsize=(16, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, ATTACKS):
        d = root / f"{key}_trustfed"
        for col, label, color in [
            ("mean_trust_honest", "honest", "#1f77b4"),
            ("mean_trust_malicious", "malicious", "#d62728"),
        ]:
            c = _curves(d, col)
            x = np.arange(1, c.shape[1] + 1)
            m, s = c.mean(0), c.std(0)
            ax.plot(x, m, color=color, label=label)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, linewidth=0)
        ax.axhline(args.threshold, color="grey", linestyle="--", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Global round")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean trust")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Trust of honest vs. malicious vehicles (30 % malicious, mean ± std over seeds)")
    fig.tight_layout()
    out = root / "trust_evolution.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
