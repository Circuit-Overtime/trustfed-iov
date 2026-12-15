"""Report-quality figures (matplotlib, Agg backend, 150 dpi).

Two entry points:

* :func:`plot_run` - figures for a single run directory (``metrics.csv``,
  ``trust.csv``, ``summary.json``).
* :func:`plot_comparison` - figures comparing every run found in the
  sub-directories of a comparison directory.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 150
PALETTE = [
    "#2a6fbb",
    "#d1495b",
    "#3a9d5d",
    "#edae49",
    "#7b4ea3",
    "#00798c",
    "#8c564b",
    "#e377c2",
    "#555555",
    "#bcbd22",
]

plt.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# --------------------------------------------------------------------------- io
def read_metrics(run_dir: str | Path) -> dict[str, np.ndarray]:
    """Read ``metrics.csv`` into ``{column: array}`` (non-numeric columns are skipped)."""
    with open(Path(run_dir) / "metrics.csv") as fh:
        rows = list(csv.DictReader(fh))
    cols: dict[str, np.ndarray] = {}
    if not rows:
        return cols
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows])
        except ValueError:
            continue
    return cols


def read_trust(run_dir: str | Path) -> np.ndarray | None:
    p = Path(run_dir) / "trust.csv"
    if not p.exists():
        return None
    with open(p) as fh:
        rd = csv.reader(fh)
        next(rd)
        rows = [[float(x) for x in r[1:]] for r in rd]
    return np.array(rows) if rows else None


def read_summary(run_dir: str | Path) -> dict:
    with open(Path(run_dir) / "summary.json") as fh:
        return json.load(fh)


def find_runs(results_dir: str | Path) -> list[Path]:
    """Sub-directories that contain a finished run, in comparison order if known."""
    res = Path(results_dir)
    runs = [
        p for p in sorted(res.iterdir()) if (p / "metrics.csv").exists() and (p / "summary.json").exists()
    ]
    cmp = res / "comparison.json"
    if cmp.exists():
        order = [s.get("name") for s in json.loads(cmp.read_text())]
        runs.sort(key=lambda p: order.index(p.name) if p.name in order else len(order))
    return runs


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- single-figure helpers
def plot_curves(
    runs: dict[str, dict[str, np.ndarray]], key: str, ylabel: str, title: str, path: Path, scale: float = 1.0
) -> Path | None:
    """Line plot of ``key`` vs round for several variants."""
    if not any(key in m for m in runs.values()):
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, (name, m) in enumerate(runs.items()):
        if key in m:
            ax.plot(
                m["round"],
                m[key] * scale,
                label=name,
                color=PALETTE[i % len(PALETTE)],
                lw=1.6,
                marker="o" if len(m["round"]) <= 15 else None,
                ms=3,
            )
    ax.set_xlabel("Global round")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False, ncol=2 if len(runs) > 5 else 1)
    return _save(fig, path)


def plot_trust(trust: np.ndarray, malicious: list[int], path: Path, title: str = "Trust evolution") -> Path:
    """Mean (and spread) of trust for honest vs malicious vehicles."""
    rounds = np.arange(1, trust.shape[0] + 1)
    mal = np.zeros(trust.shape[1], dtype=bool)
    mal[[m for m in malicious if m < trust.shape[1]]] = True
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for mask, label, color in (
        (~mal, "Honest vehicles", PALETTE[0]),
        (mal, "Malicious vehicles", PALETTE[1]),
    ):
        if not mask.any():
            continue
        sub = trust[:, mask]
        mean = sub.mean(1)
        ax.plot(rounds, mean, color=color, lw=2, label=f"{label} (n={mask.sum()})")
        ax.fill_between(
            rounds, np.percentile(sub, 10, axis=1), np.percentile(sub, 90, axis=1), color=color, alpha=0.15
        )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Global round")
    ax.set_ylabel("Trust score")
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    return _save(fig, path)


def plot_bars(
    names: list[str],
    values: list[float | None],
    ylabel: str,
    title: str,
    path: Path,
    fmt: str = "{:.3f}",
    color: str | None = None,
) -> Path:
    vals = [np.nan if v is None else float(v) for v in values]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.75 * len(names) + 2), 4.0))
    x = np.arange(len(names))
    colors = [color or PALETTE[i % len(PALETTE)] for i in range(len(names))]
    bars = ax.bar(x, np.nan_to_num(vals), color=colors, edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            ax.annotate(
                fmt.format(v),
                (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center",
                va="bottom",
                fontsize=7,
                xytext=(0, 2),
                textcoords="offset points",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(
        names, rotation=30 if len(names) > 3 else 0, ha="right" if len(names) > 3 else "center"
    )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def plot_comm_bars(names: list[str], up_mb: list[float], down_mb: list[float], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(max(5.0, 0.75 * len(names) + 2), 4.0))
    x = np.arange(len(names))
    ax.bar(x, up_mb, color=PALETTE[0], label="Upload", edgecolor="black", linewidth=0.4)
    ax.bar(x, down_mb, bottom=up_mb, color=PALETTE[3], label="Download", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(
        names, rotation=30 if len(names) > 3 else 0, ha="right" if len(names) > 3 else "center"
    )
    ax.set_ylabel("Total traffic (MB)")
    ax.set_title("Communication cost")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def plot_energy(runs: dict[str, dict[str, np.ndarray]], path: Path) -> Path:
    """Cumulative energy (left) and alive vehicles (right) vs round."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (name, m) in enumerate(runs.items()):
        c = PALETTE[i % len(PALETTE)]
        a1.plot(m["round"], np.cumsum(m["energy_j"]) / 1e3, label=name, color=c, lw=1.6)
        a2.plot(m["round"], m["alive_vehicles"], label=name, color=c, lw=1.6)
    a1.set_xlabel("Global round")
    a1.set_ylabel("Cumulative energy (kJ)")
    a1.set_title("Energy consumption")
    a2.set_xlabel("Global round")
    a2.set_ylabel("Alive vehicles")
    a2.set_title("Network lifetime")
    a2.legend(loc="best", frameon=False)
    return _save(fig, path)


# --------------------------------------------------------------------------- entry points
def plot_run(run_dir: str | Path) -> list[Path]:
    """Figures for one run: accuracy/F1, trust, network, energy."""
    run = Path(run_dir)
    m = read_metrics(run)
    s = read_summary(run)
    name = s.get("name", run.name)
    files: list[Path] = []
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, (k, lbl) in enumerate((("accuracy", "Accuracy"), ("f1", "Macro F1"))):
        ax.plot(m["round"], m[k], label=lbl, color=PALETTE[i], lw=1.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Global round")
    ax.set_ylabel("Score")
    ax.set_title(f"Test performance - {name}")
    ax.legend(frameon=False)
    files.append(_save(fig, run / "accuracy.png"))
    trust = read_trust(run)
    if trust is not None:
        files.append(
            plot_trust(trust, s.get("malicious_vehicles", []), run / "trust.png", f"Trust evolution - {name}")
        )
    files.append(plot_energy({name: m}, run / "energy.png"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(m["round"], m["pdr"], color=PALETTE[2], lw=1.6)
    a1.set_ylim(0, 1.05)
    a1.set_xlabel("Global round")
    a1.set_ylabel("Packet delivery ratio")
    a1.set_title("PDR")
    a2.bar(m["round"], m["num_selected"], color=PALETTE[0], alpha=0.5, label="Selected")
    a2.bar(m["round"], m["num_received"], color=PALETTE[0], label="Received")
    if "num_malicious_received" in m and np.nansum(m["num_malicious_received"]) > 0:
        a2.bar(m["round"], m["num_malicious_received"], color=PALETTE[1], label="Malicious received")
    a2.set_xlabel("Global round")
    a2.set_ylabel("Vehicles")
    a2.set_title("Participation")
    a2.legend(frameon=False)
    files.append(_save(fig, run / "network.png"))
    return files


def plot_comparison(results_dir: str | Path) -> list[Path]:
    """Comparison figures over every run sub-directory of ``results_dir``."""
    res = Path(results_dir)
    runs = find_runs(res)
    if not runs:
        return []
    metrics = {p.name: read_metrics(p) for p in runs}
    sums = {p.name: read_summary(p) for p in runs}
    names = list(metrics)
    files: list[Path | None] = [
        plot_curves(metrics, "accuracy", "Test accuracy", "Accuracy vs. round", res / "accuracy.png"),
        plot_curves(metrics, "f1", "Macro F1", "F1 vs. round", res / "f1.png"),
        plot_curves(metrics, "loss", "Test loss", "Loss vs. round", res / "loss.png"),
        plot_comm_bars(
            names,
            [sums[n]["total_upload_bytes"] / 1e6 for n in names],
            [sums[n]["total_download_bytes"] / 1e6 for n in names],
            res / "communication.png",
        ),
        plot_energy(metrics, res / "energy.png"),
        plot_bars(
            names,
            [sums[n]["final_accuracy"] for n in names],
            "Final test accuracy",
            "Final accuracy",
            res / "final_accuracy.png",
        ),
    ]
    attacked = [n for n in names if sums[n].get("config", {}).get("attack", "none") != "none"]
    if attacked:
        res_vals = [sums[n].get("attack_resilience") for n in attacked]
        if any(v is not None for v in res_vals):
            files.append(
                plot_bars(
                    attacked,
                    res_vals,
                    "Accuracy attacked / clean",
                    "Attack resilience",
                    res / "attack_resilience.png",
                )
            )
        files.append(
            plot_bars(
                attacked,
                [sums[n].get("poisoning_success_rate") for n in attacked],
                "Attack success rate",
                "Poisoning success (lower is better)",
                res / "attack_success.png",
                color=PALETTE[1],
            )
        )
        # trust evolution of each attacked variant (honest vs malicious mean)
        # keep the figure readable: prefer trust-weighted variants, at most 6 lines pairs
        trusty = [n for n in attacked if sums[n].get("config", {}).get("aggregation") == "trust_weighted"]
        shown = (trusty or attacked)[:6]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        drawn = False
        for i, n in enumerate(shown):
            t = read_trust(res / n)
            mal = sums[n].get("malicious_vehicles", [])
            if t is None or not mal:
                continue
            mask = np.zeros(t.shape[1], dtype=bool)
            mask[mal] = True
            r = np.arange(1, t.shape[0] + 1)
            c = PALETTE[i % len(PALETTE)]
            ax.plot(r, t[:, ~mask].mean(1), color=c, lw=1.6, label=f"{n} honest")
            ax.plot(r, t[:, mask].mean(1), color=c, lw=1.6, ls="--", label=f"{n} malicious")
            drawn = True
        if drawn:
            ax.set_ylim(0, 1)
            ax.set_xlabel("Global round")
            ax.set_ylabel("Mean trust")
            ax.set_title("Trust: honest (solid) vs malicious (dashed)")
            ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
            files.append(_save(fig, res / "trust.png"))
        else:
            plt.close(fig)
    if any(sums[n].get("final_epsilon", 0) for n in names):
        files.append(
            plot_bars(
                names,
                [sums[n].get("membership_inference_auc") for n in names],
                "Membership-inference AUC",
                "Privacy leakage (0.5 = none)",
                res / "privacy_mia.png",
            )
        )
    return [f for f in files if f is not None]
