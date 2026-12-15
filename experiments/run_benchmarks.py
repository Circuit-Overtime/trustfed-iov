"""Run the TrustFed-IoV benchmark suites.

Every suite is a list of named variants (base config + dotted overrides). For
each suite the script writes ``results/<suite>/``:

* ``<variant>/`` - metrics.csv, trust.csv, summary.json, config.yaml
* ``comparison.{csv,json,md}`` - one row per variant
* ``*.png`` - accuracy/F1/loss curves, communication, energy, attack figures

With several seeds (``--seeds 42 43 44``) every variant is run once per seed:

* ``<variant>/seed<k>/`` - one run directory per seed
* ``seed<k>/comparison.{csv,json,md}`` - the per-seed comparison tables
* ``comparison.{csv,json,md}`` - mean ± std across seeds of the key metrics
  (attack resilience is computed against the clean run of the same defence
  and the *same seed* before averaging)
* ``*.png`` - mean curves with a shaded ±1 std band, bars with std error bars

``<out>/environment.json`` records the Python / library versions, the git
commit and the command line, so that the numbers can be reproduced.

Usage::

    python experiments/run_benchmarks.py                 # every suite
    python experiments/run_benchmarks.py --suite all --quick
    python experiments/run_benchmarks.py --suite attacks --quick
    python experiments/run_benchmarks.py --suite algorithms models --set fl.rounds=20
    python experiments/run_benchmarks.py --suite attacks selection --seeds 42 43 44 --jobs 4
    python experiments/run_benchmarks.py --list

Suites: algorithms, attacks, compression, privacy, models, selection, hierarchy
(defined in ``configs/suites.yaml``, except ``attacks`` which is generated
below) plus ``xgboost`` (centralised / federated-bagging XGBoost reference
rows, needs the optional ``xgboost`` dependency). ``all`` selects every suite.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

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
#: Baseline defences are deliberately *not* mobility-aware (``sim.predictor: off``):
#: random selection + a classical (robust) aggregation rule, as in the literature.
NON_MOBILITY_AWARE = {"security.selection": "random", "sim.predictor": "off"}
DEFENCES = {
    # name: overrides on top of configs/default.yaml
    "fedavg": {**NON_MOBILITY_AWARE, "security.aggregation": "fedavg"},
    "median": {**NON_MOBILITY_AWARE, "security.aggregation": "median"},
    "krum": {**NON_MOBILITY_AWARE, "security.aggregation": "krum"},
    "trustfed": {},
}

#: Metrics aggregated across seeds: (summary key, table header, format, scale).
SEED_METRICS: list[tuple[str, str, str, float]] = [
    ("final_accuracy_last5", "Acc (last 5)", "{:.4f}", 1.0),
    ("final_f1_last5", "F1 (last 5)", "{:.4f}", 1.0),
    ("convergence_round", "Conv. rnd", "{:.1f}", 1.0),
    ("total_comm_mb", "Comm (MB)", "{:.2f}", 1.0),
    ("total_upload_bytes", "Upload (MB)", "{:.2f}", 1e-6),
    ("total_energy_j", "Energy (J)", "{:.0f}", 1.0),
    ("network_lifetime", "Lifetime (rnd)", "{:.1f}", 1.0),
    ("final_operational", "Operational (end)", "{:.1f}", 1.0),
    ("mean_latency_s", "Latency (s)", "{:.3f}", 1.0),
    ("mean_pdr", "PDR", "{:.3f}", 1.0),
    ("mean_v2i_pdr", "V2I PDR", "{:.3f}", 1.0),
    ("attack_resilience", "Resilience", "{:.3f}", 1.0),
    ("detection_precision", "Det. prec.", "{:.2f}", 1.0),
    ("detection_recall", "Det. recall", "{:.2f}", 1.0),
    ("membership_inference_auc", "MIA AUC", "{:.3f}", 1.0),
    ("final_epsilon", "epsilon", "{:.2f}", 1.0),
]


# --------------------------------------------------------------------------- suites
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


# --------------------------------------------------------------------------- environment
def _version(module: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(module)
    except Exception:  # noqa: BLE001 - not installed / no metadata
        return None


def environment_info(argv: list[str] | None = None) -> dict[str, Any]:
    """Interpreter, library versions, git commit and command line of this run."""
    import torch

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - not a git checkout / git missing
        commit = None
    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
        "packages": {
            "trustfed-iov": _version("trustfed-iov"),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit-learn": _version("scikit-learn"),
            "xgboost": _version("xgboost"),
            "matplotlib": _version("matplotlib"),
            "pyyaml": _version("pyyaml"),
        },
        "torch_threads": torch.get_num_threads(),
        "argv": list(sys.argv[1:] if argv is None else argv),
    }


# --------------------------------------------------------------------------- running
def _run_worker(cfg_dict: dict, out_dir: str, progress: bool, single_thread: bool) -> dict:
    """Run one config in a (possibly separate) process and save it; returns the summary."""
    if single_thread:
        import torch

        torch.set_num_threads(1)
    from trustfed.core.runner import Experiment

    h = Experiment(Config.from_dict(cfg_dict)).run(progress=progress)
    h.save(out_dir)
    return h.summary


def _defence(cfg: Config) -> tuple[str, str]:
    return (cfg.security.aggregation, cfg.security.selection)


def run_configs(
    cfgs: list[Config], out_dirs: list[Path], jobs: int = 1, progress: bool = False
) -> list[dict]:
    """Run ``cfgs`` (in parallel with ``jobs > 1``), save each run to ``out_dirs``.

    Attacked runs then get ``attack_resilience`` relative to the clean run with the
    same defence (aggregation + selection) *and seed*, else the first clean run of
    the same seed - the same rule as :func:`trustfed.cli.compare_configs`.
    """
    from trustfed.core.runner import History

    args = [(c.to_dict(), str(d), progress, jobs > 1) for c, d in zip(cfgs, out_dirs)]
    if jobs > 1:
        import multiprocessing as mp

        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            futures = [ex.submit(_run_worker, *a) for a in args]
            summaries = []
            for i, f in enumerate(futures):
                summaries.append(f.result())
                log.info("(%d/%d) finished %s", i + 1, len(cfgs), cfgs[i].name)
    else:
        summaries = []
        for i, a in enumerate(args):
            log.info("(%d/%d) running %s (seed %d)", i + 1, len(cfgs), cfgs[i].name, cfgs[i].seed)
            summaries.append(_run_worker(*a))

    for i, cfg in enumerate(cfgs):
        if cfg.security.attack == "none":
            continue
        cleans = [j for j, c in enumerate(cfgs) if c.security.attack == "none" and c.seed == cfg.seed]
        if not cleans:
            continue
        ref = next((j for j in cleans if _defence(cfgs[j]) == _defence(cfg)), cleans[0])
        h = History.load(out_dirs[i])
        h.set_clean_reference(summaries[ref]["final_accuracy_last5"])
        h.summary["clean_reference"] = cfgs[ref].name
        h.save(out_dirs[i])
        summaries[i] = h.summary
    return summaries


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


# --------------------------------------------------------------------------- multi-seed aggregation
def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return None if math.isnan(float(v)) else float(v)


def aggregate_seeds(per_seed: dict[int, list[dict]], metrics: Iterable[str] | None = None) -> list[dict]:
    """Mean / std across seeds of every metric, one row per variant (first-seed order).

    Each row has ``name``, ``seeds`` and per metric ``<key>_mean``, ``<key>_std``
    and ``<key>_n`` (number of seeds with a value; e.g. ``network_lifetime`` or
    ``convergence_round`` are ``None`` when never reached and are averaged over
    the seeds that reached them).
    """
    seeds = sorted(per_seed)
    names: list[str] = []
    for s in seeds:
        names += [r["name"] for r in per_seed[s] if r["name"] not in names]
    keys = list(metrics) if metrics is not None else [k for k, *_ in SEED_METRICS]
    if metrics is None:
        keys += ["final_accuracy", "best_accuracy", "final_f1_last5", "wall_time_s"]
    rows = []
    for name in names:
        runs = [r for s in seeds for r in per_seed[s] if r["name"] == name]
        row: dict[str, Any] = {"name": name, "seeds": len(runs)}
        for k in keys:
            vals = [x for x in (_num(r.get(k)) for r in runs) if x is not None]
            row[f"{k}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None)
            row[f"{k}_n"] = len(vals)
        cfg = runs[0].get("config") if runs else None
        if cfg:
            row["config"] = cfg
        rows.append(row)
    return rows


def _pm(row: dict, key: str, fmt: str, scale: float, total: int) -> str:
    m, s, n = row.get(f"{key}_mean"), row.get(f"{key}_std"), row.get(f"{key}_n", 0)
    if m is None:
        return "-"
    txt = f"{fmt.format(m * scale)} ± {fmt.format((s or 0.0) * scale)}"
    return txt if n == total else f"{txt} ({n}/{total})"


def write_seed_comparison(rows: list[dict], out: Path, seeds: list[int]) -> None:
    """``comparison.{json,csv,md}`` with mean ± std across ``seeds``."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps({"seeds": seeds, "rows": rows}, indent=2))
    present = [m for m in SEED_METRICS if any(r.get(f"{m[0]}_n") for r in rows)]
    flat = [k for k in (rows[0] if rows else {}) if k != "config"]
    with open(out / "comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(flat)
        for r in rows:
            w.writerow([r.get(k) for k in flat])
    lines = [
        f"Mean ± std over seeds {', '.join(map(str, seeds))} "
        "(a `(k/n)` suffix: metric only defined for k of the n seeds).\n",
        "| Variant | " + " | ".join(h for _, h, _, _ in present) + " |",
        "|---|" + "|".join("---" for _ in present) + "|",
    ]
    for r in rows:
        cells = [_pm(r, k, f, sc, len(seeds)) for k, _, f, sc in present]
        lines.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n")


def _seed_metric_curves(out: Path, names: list[str], seeds: list[int], key: str) -> dict:
    from trustfed.eval.plots import read_metrics

    curves = {}
    for n in names:
        ys = []
        for s in seeds:
            run = out / n / f"seed{s}"
            if (run / "metrics.csv").exists():
                m = read_metrics(run)
                if key in m:
                    ys.append((m["round"], m[key]))
        if ys:
            r = min(len(x) for x, _ in ys)
            arr = np.stack([y[:r] for _, y in ys])
            curves[n] = (ys[0][0][:r], arr.mean(0), arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(r))
    return curves


def plot_seed_comparison(out: Path, rows: list[dict], seeds: list[int]) -> list[Path]:
    """Mean ± std figures of a multi-seed suite."""
    import matplotlib.pyplot as plt

    from trustfed.eval.plots import PALETTE

    names = [r["name"] for r in rows]
    files = []
    for key, ylabel, fname, scale in [
        ("accuracy", "Test accuracy", "accuracy.png", 1.0),
        ("f1", "Macro F1", "f1.png", 1.0),
        ("loss", "Test loss", "loss.png", 1.0),
        ("energy_j", "Energy per round (kJ)", "energy.png", 1e-3),
        ("alive_vehicles", "Alive vehicles", "alive.png", 1.0),
    ]:
        curves = _seed_metric_curves(out, names, seeds, key)
        if not curves:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for i, (n, (x, m, s)) in enumerate(curves.items()):
            c = PALETTE[i % len(PALETTE)]
            ax.plot(x, m * scale, label=n, color=c, lw=1.6)
            ax.fill_between(x, (m - s) * scale, (m + s) * scale, color=c, alpha=0.18, lw=0)
        ax.set_xlabel("Global round")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} (mean ± std, {len(seeds)} seeds)")
        ax.legend(loc="best", frameon=False, ncol=2 if len(curves) > 5 else 1)
        fig.tight_layout()
        fig.savefig(out / fname, bbox_inches="tight")
        plt.close(fig)
        files.append(out / fname)
    for key, ylabel, fname, scale in [
        ("final_accuracy_last5", "Accuracy (last 5 rounds)", "final_accuracy.png", 1.0),
        ("total_comm_mb", "Communication (MB)", "communication.png", 1.0),
        ("total_energy_j", "Total energy (kJ)", "total_energy.png", 1e-3),
        ("attack_resilience", "Accuracy attacked / clean", "attack_resilience.png", 1.0),
    ]:
        sel = [r for r in rows if r.get(f"{key}_mean") is not None]
        if not sel:
            continue
        fig, ax = plt.subplots(figsize=(max(5.0, 0.55 * len(sel) + 2), 4.0))
        x = np.arange(len(sel))
        ax.bar(
            x,
            [r[f"{key}_mean"] * scale for r in sel],
            yerr=[(r[f"{key}_std"] or 0.0) * scale for r in sel],
            color=PALETTE[0],
            capsize=3,
        )
        ax.set_xticks(x, [r["name"] for r in sel], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} (mean ± std, {len(seeds)} seeds)")
        fig.tight_layout()
        fig.savefig(out / fname, bbox_inches="tight")
        plt.close(fig)
        files.append(out / fname)
    return files


def plot_attack_panels(out: Path, seeds: list[int] | None = None) -> Path:
    """One accuracy-vs-round panel per attack comparing the defences (mean ± std with seeds)."""
    import matplotlib.pyplot as plt

    from trustfed.eval.plots import PALETTE, read_metrics

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, atk in zip(axes.flat, ["clean", *ATTACKS]):
        for i, d in enumerate(DEFENCES):
            name = f"{atk}_{d}"
            if seeds:
                curves = _seed_metric_curves(out, [name], seeds, "accuracy")
                if name in curves:
                    x, m, s = curves[name]
                    ax.plot(x, m, label=d, color=PALETTE[i], lw=1.6)
                    ax.fill_between(x, m - s, m + s, color=PALETTE[i], alpha=0.18, lw=0)
            elif (out / name / "metrics.csv").exists():
                m = read_metrics(out / name)
                ax.plot(m["round"], m["accuracy"], label=d, color=PALETTE[i], lw=1.6)
        ax.set_title(atk.replace("_", " "))
        ax.set_xlabel("Global round")
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy")
    axes.flat[0].legend(frameon=False)
    suffix = f", mean ± std over {len(seeds)} seeds" if seeds else ""
    fig.suptitle(f"Accuracy under attack (30% malicious vehicles{suffix})")
    fig.tight_layout()
    path = out / "attack_panels.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- suite drivers
def run_suite_single(
    suite: str, spec: dict, common: dict, out: Path, jobs: int, progress: bool
) -> list[dict]:
    if suite == "xgboost":
        return run_xgboost(out, common)
    cfgs = build_configs(suite, spec, common)
    if jobs > 1:
        out.mkdir(parents=True, exist_ok=True)
        rows = run_configs(cfgs, [out / c.name for c in cfgs], jobs=jobs, progress=progress)
        write_comparison(rows, out)
    else:
        rows = compare_configs(cfgs, out, progress=progress)
    plot_comparison(out)
    if suite == "attacks":
        plot_attack_panels(out)
    return rows


def run_suite_seeds(
    suite: str, spec: dict, common: dict, out: Path, seeds: list[int], jobs: int, progress: bool
) -> list[dict]:
    per_seed: dict[int, list[dict]] = {}
    if suite == "xgboost":
        for s in seeds:
            per_seed[s] = run_xgboost(out / f"seed{s}", {**common, "seed": s})
        rows = aggregate_seeds(per_seed, ["final_accuracy", "final_f1", "wall_time_s"])
        write_xgb = [
            ("final_accuracy", "Accuracy", "{:.4f}", 1.0),
            ("final_f1", "F1", "{:.4f}", 1.0),
        ]
        lines = ["| Variant | " + " | ".join(h for _, h, _, _ in write_xgb) + " |", "|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['name']} | "
                + " | ".join(_pm(r, k, f, sc, len(seeds)) for k, _, f, sc in write_xgb)
                + " |"
            )
        (out / "comparison.json").write_text(json.dumps({"seeds": seeds, "rows": rows}, indent=2))
        (out / "comparison.md").write_text(f"Mean ± std over seeds {seeds}.\n\n" + "\n".join(lines) + "\n")
        return rows

    cfgs, dirs = [], []
    for s in seeds:
        for c in build_configs(suite, spec, {**common, "seed": s}):
            cfgs.append(c)
            dirs.append(out / c.name / f"seed{s}")
    summaries = run_configs(cfgs, dirs, jobs=jobs, progress=progress)
    for c, summ in zip(cfgs, summaries):
        per_seed.setdefault(c.seed, []).append(summ)
    for s, rows_s in per_seed.items():
        (out / f"seed{s}").mkdir(parents=True, exist_ok=True)
        write_comparison(rows_s, out / f"seed{s}")
    rows = aggregate_seeds(per_seed)
    write_seed_comparison(rows, out, seeds)
    plot_seed_comparison(out, rows, seeds)
    if suite == "attacks":
        plot_attack_panels(out, seeds)
    return rows


def main(argv: list[str] | None = None) -> int:
    suites = suite_definitions()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--suite", nargs="+", default=None, help=f"suites to run, or 'all' (default: all) {sorted(suites)}"
    )
    p.add_argument("--quick", action="store_true", help=f"small/fast settings {QUICK}")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every variant")
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="run every variant once per seed and report mean ± std (default: the config's single seed)",
    )
    p.add_argument("--jobs", "-j", type=int, default=1, help="parallel runs (processes, 1 torch thread each)")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--progress", action="store_true", help="per-round log lines")
    p.add_argument("--list", action="store_true", help="list suites and variants and exit")
    args = p.parse_args(argv)

    if args.list:
        for s, spec in suites.items():
            print(f"{s}: {', '.join(spec['variants']) or '(baseline rows)'}")  # noqa: T201
        return 0
    chosen = args.suite or ["all"]
    if "all" in chosen:
        chosen = list(suites)
    unknown = set(chosen) - set(suites)
    if unknown:
        p.error(f"unknown suite(s): {sorted(unknown)} (choose from {sorted(suites)} or 'all')")
    if args.jobs < 1:
        p.error("--jobs must be >= 1")
    seeds = list(dict.fromkeys(args.seeds)) if args.seeds else None
    common = {**(QUICK if args.quick else {}), **parse_sets(args.set)}
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    env = environment_info(argv)
    env.update(
        {"suites": chosen, "seeds": seeds, "jobs": args.jobs, "quick": args.quick, "overrides": common}
    )
    (out_root / "environment.json").write_text(json.dumps(env, indent=2, default=str))

    index = {}
    for suite in chosen:
        t0 = time.time()
        out = out_root / suite
        log.info("=== suite %s -> %s%s", suite, out, f" (seeds {seeds})" if seeds else "")
        try:
            if seeds and len(seeds) > 1:
                rows = run_suite_seeds(suite, suites[suite], common, out, seeds, args.jobs, args.progress)
            else:
                c = {**common, "seed": seeds[0]} if seeds else common
                rows = run_suite_single(suite, suites[suite], c, out, args.jobs, args.progress)
        except ImportError as exc:  # optional dependency (xgboost)
            if suite != "xgboost":
                raise
            log.warning("skipping xgboost suite: %s", exc)
            continue
        index[suite] = {
            "variants": [r["name"] for r in rows],
            "seeds": seeds,
            "seconds": round(time.time() - t0, 1),
        }
        log.info("suite %s done in %.1fs\n%s", suite, time.time() - t0, (out / "comparison.md").read_text())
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
