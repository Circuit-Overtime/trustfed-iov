"""Run the TrustFed-IoV benchmark suites.

Every suite is a list of named variants (base config + dotted overrides). For
each suite the script writes ``results/<suite>/``:

* ``<variant>/`` - metrics.csv, trust.csv, summary.json, config.yaml
* ``comparison.{csv,json,md}`` - one row per variant
* ``*.png`` - accuracy/F1/loss curves, communication, energy, attack figures

Usage::

    python experiments/run_benchmarks.py                 # every suite
    python experiments/run_benchmarks.py --suite attacks --quick
    python experiments/run_benchmarks.py --suite algorithms models --set fl.rounds=20
    python experiments/run_benchmarks.py --list

Suites: algorithms, attacks, compression, privacy, models, selection, hierarchy
(defined in ``configs/suites.yaml``, except ``attacks`` which is generated
below) plus ``xgboost`` (centralised / federated-bagging XGBoost reference
rows, needs the optional ``xgboost`` dependency).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trustfed.cli import compare_configs, load_config, parse_sets, write_comparison  # noqa: E402
from trustfed.config import Config  # noqa: E402
from trustfed.eval.plots import plot_comparison  # noqa: E402
from trustfed.utils import get_logger  # noqa: E402

log = get_logger("trustfed.bench")
CONFIGS = ROOT / "configs"

QUICK = {
    "fl.rounds": 20,
    "sim.num_vehicles": 20,
    "sim.num_rsus": 6,
    "data.num_samples": 6000,
}

ATTACKS = ["label_flip", "sign_flip", "gaussian", "scaling", "free_rider"]
DEFENCES = {
    # name: overrides on top of configs/default.yaml
    "fedavg": {"security.selection": "random", "security.aggregation": "fedavg", "sim.predictor": "none"},
    "median": {"security.selection": "random", "security.aggregation": "median", "sim.predictor": "none"},
    "krum": {"security.selection": "random", "security.aggregation": "krum", "sim.predictor": "none"},
    "trustfed": {},
}


def suite_definitions() -> dict[str, dict]:
    """``{suite: {"base": path, "variants": {name: overrides}}}``."""
    with open(CONFIGS / "suites.yaml") as fh:
        suites = yaml.safe_load(fh)
    variants: dict[str, dict] = {f"clean_{d}": dict(ov) for d, ov in reversed(DEFENCES.items())}
    for atk in ATTACKS:
        for d, ov in DEFENCES.items():
            variants[f"{atk}_{d}"] = {**ov, "security.attack": atk, "security.malicious_frac": 0.3}
    suites["attacks"] = {"base": "default.yaml", "variants": variants}
    suites["xgboost"] = {"base": "default.yaml", "variants": {}}
    return suites


def build_configs(suite: str, spec: dict, common: dict) -> list[Config]:
    cfgs = []
    for name, overrides in spec["variants"].items():
        ov = {**(overrides or {}), **common, "name": name}
        cfgs.append(load_config(CONFIGS / spec["base"], ov))
    return cfgs


def run_xgboost(out: Path, common: dict) -> list[dict]:
    """Centralised XGBoost vs. federated bagging of per-vehicle XGBoost models."""
    from sklearn.metrics import accuracy_score, f1_score

    from trustfed.data.iov_dataset import make_iov_dataset
    from trustfed.data.partition import partition
    from trustfed.models.xgb import XGBoostBaseline, federated_xgb_bagging

    cfg = load_config(CONFIGS / "default.yaml", common)
    rng = np.random.default_rng(cfg.seed)
    Xtr, ytr, Xte, yte = make_iov_dataset(cfg.data, cfg.seed)
    C = cfg.data.num_classes
    rows = []
    t = time.time()
    pred = XGBoostBaseline(num_classes=C, seed=cfg.seed).fit(Xtr, ytr).predict(Xte)
    rows.append(
        {
            "name": "xgboost_centralised",
            "final_accuracy": float(accuracy_score(yte, pred)),
            "final_f1": float(f1_score(yte, pred, average="macro")),
            "wall_time_s": time.time() - t,
        }
    )
    parts = partition(ytr, cfg.sim.num_vehicles, cfg.data.partition, cfg.data.dirichlet_alpha, rng)
    t = time.time()
    pred = federated_xgb_bagging([(Xtr[p], ytr[p]) for p in parts], Xte, num_classes=C, seed=cfg.seed)
    rows.append(
        {
            "name": "xgboost_federated_bagging",
            "final_accuracy": float(accuracy_score(yte, pred)),
            "final_f1": float(f1_score(yte, pred, average="macro")),
            "wall_time_s": time.time() - t,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    write_comparison(rows, out)
    return rows


def plot_attack_panels(out: Path) -> Path:
    """One accuracy-vs-round panel per attack comparing the defences."""
    import matplotlib.pyplot as plt

    from trustfed.eval.plots import PALETTE, read_metrics

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, atk in zip(axes.flat, ["clean", *ATTACKS]):
        for i, d in enumerate(DEFENCES):
            run = out / f"{atk}_{d}"
            if (run / "metrics.csv").exists():
                m = read_metrics(run)
                ax.plot(m["round"], m["accuracy"], label=d, color=PALETTE[i], lw=1.6)
        ax.set_title(atk.replace("_", " "))
        ax.set_xlabel("Global round")
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy")
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Accuracy under attack (30% malicious vehicles)")
    fig.tight_layout()
    path = out / "attack_panels.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    suites = suite_definitions()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", nargs="+", default=None, help=f"suites to run (default: all) {sorted(suites)}")
    p.add_argument("--quick", action="store_true", help=f"small/fast settings {QUICK}")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every variant")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--progress", action="store_true", help="per-round log lines")
    p.add_argument("--list", action="store_true", help="list suites and variants and exit")
    args = p.parse_args(argv)

    if args.list:
        for s, spec in suites.items():
            print(f"{s}: {', '.join(spec['variants']) or '(baseline rows)'}")  # noqa: T201
        return 0
    chosen = args.suite or list(suites)
    unknown = set(chosen) - set(suites)
    if unknown:
        p.error(f"unknown suite(s): {sorted(unknown)}")
    common = {**(QUICK if args.quick else {}), **parse_sets(args.set)}
    out_root = Path(args.out)
    index = {}
    for suite in chosen:
        t0 = time.time()
        out = out_root / suite
        log.info("=== suite %s -> %s", suite, out)
        if suite == "xgboost":
            try:
                rows = run_xgboost(out, common)
            except ImportError as exc:  # optional dependency
                log.warning("skipping xgboost suite: %s", exc)
                continue
        else:
            rows = compare_configs(build_configs(suite, suites[suite], common), out, progress=args.progress)
            plot_comparison(out)
            if suite == "attacks":
                plot_attack_panels(out)
        index[suite] = {"variants": [r["name"] for r in rows], "seconds": round(time.time() - t0, 1)}
        log.info("suite %s done in %.1fs\n%s", suite, time.time() - t0, (out / "comparison.md").read_text())
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "index.json").write_text(json.dumps(index, indent=2))
    # one combined markdown report of every suite that has been run so far
    parts = ["# TrustFed-IoV benchmark results\n"]
    for d in sorted(out_root.iterdir()):
        if (d / "comparison.md").exists():
            parts.append(f"## {d.name}\n\n{(d / 'comparison.md').read_text()}")
    (out_root / "SUMMARY.md").write_text("\n".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
