"""Command-line interface (``trustfed`` / ``python -m trustfed``).

Examples
--------
::

    trustfed run --config configs/default.yaml --set fl.rounds=5 --out results/default
    trustfed compare --configs configs/baseline_fedavg.yaml configs/default.yaml --out results/compare
    trustfed plot --results results/compare
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from trustfed.config import Config
from trustfed.utils import get_logger

log = get_logger("trustfed.cli")


# --------------------------------------------------------------------------- config helpers
def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config_dict(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving an optional ``base: other.yaml`` (relative path)."""
    path = Path(path)
    with open(path) as fh:
        d = yaml.safe_load(fh) or {}
    base = d.pop("base", None)
    if base:
        d = _deep_merge(load_config_dict(path.parent / base), d)
    return d


def parse_sets(items: list[str] | None) -> dict[str, Any]:
    """``["fl.rounds=5", "privacy.dp=true"]`` -> ``{"fl.rounds": 5, "privacy.dp": True}``."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def load_config(path: str | Path | None, sets: list[str] | dict | None = None) -> Config:
    cfg = Config.from_dict(load_config_dict(path)) if path else Config()
    overrides = sets if isinstance(sets, dict) else parse_sets(sets)
    return cfg.override(overrides) if overrides else cfg


# --------------------------------------------------------------------------- comparison
def compare_configs(cfgs: list[Config], out_dir: str | Path, progress: bool = False) -> list[dict]:
    """Run every config, save each under ``out_dir/<name>`` and write the comparison table.

    Attacked runs get ``attack_resilience`` relative to the clean run
    (``security.attack == "none"``) with the same aggregation and selection
    rule, else the first clean run of the list.
    """
    from trustfed.core.runner import Experiment

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    histories = []
    for i, cfg in enumerate(cfgs):
        log.info("(%d/%d) running %s", i + 1, len(cfgs), cfg.name)
        h = Experiment(cfg).run(progress=progress)
        histories.append(h)
    cleans = [h for h in histories if h.cfg.security.attack == "none"]

    def _defence(h):
        return (h.cfg.security.aggregation, h.cfg.security.selection)

    summaries = []
    for h in histories:
        if cleans and h.cfg.security.attack != "none":
            # prefer the clean run that uses the same defence (aggregation + selection)
            ref = next((c for c in cleans if _defence(c) == _defence(h)), cleans[0])
            h.set_clean_reference(ref.summary["final_accuracy_last5"])
            h.summary["clean_reference"] = ref.cfg.name
        h.save(out / h.cfg.name)
        summaries.append(h.summary)
    write_comparison(summaries, out)
    return summaries


TABLE_COLUMNS = [
    ("name", "Variant", "{}"),
    ("final_accuracy", "Acc", "{:.4f}"),
    ("final_accuracy_last5", "Acc (last 5)", "{:.4f}"),
    ("best_accuracy", "Best acc", "{:.4f}"),
    ("final_f1", "F1", "{:.4f}"),
    ("convergence_round", "Conv. rnd", "{}"),
    ("total_comm_mb", "Comm (MB)", "{:.2f}"),
    ("total_energy_j", "Energy (J)", "{:.0f}"),
    ("mean_latency_s", "Latency (s)", "{:.3f}"),
    ("mean_pdr", "PDR", "{:.3f}"),
    ("poisoning_success_rate", "ASR", "{:.3f}"),
    ("attack_resilience", "Resilience", "{:.3f}"),
    ("detection_recall", "Det. recall", "{:.2f}"),
    ("membership_inference_auc", "MIA AUC", "{:.3f}"),
    ("final_epsilon", "epsilon", "{:.2f}"),
    ("wall_time_s", "Time (s)", "{:.1f}"),
]


def _fmt(fmt: str, v: Any) -> str:
    if v is None:
        return "-"
    try:
        return fmt.format(v)
    except (ValueError, TypeError):
        return str(v)


def write_comparison(summaries: list[dict], out_dir: str | Path) -> None:
    """Write ``comparison.csv``, ``comparison.json`` and ``comparison.md``."""
    import csv

    out = Path(out_dir)
    with open(out / "comparison.json", "w") as fh:
        json.dump(summaries, fh, indent=2, default=str)
    keys = [k for k in summaries[0] if not isinstance(summaries[0][k], dict | list)] if summaries else []
    with open(out / "comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for s in summaries:
            w.writerow([s.get(k) for k in keys])
    lines = [
        "| " + " | ".join(c[1] for c in TABLE_COLUMNS) + " |",
        "|" + "|".join("---" for _ in TABLE_COLUMNS) + "|",
    ]
    for s in summaries:
        lines.append("| " + " | ".join(_fmt(f, s.get(k)) for k, _, f in TABLE_COLUMNS) + " |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- commands
def cmd_run(args: argparse.Namespace) -> int:
    from trustfed.core.runner import Experiment

    cfg = load_config(args.config, args.set)
    if args.name:
        cfg = cfg.override({"name": args.name})
    out = Path(args.out or Path(cfg.output_dir) / cfg.name)
    h = Experiment(cfg).run(progress=not args.quiet)
    h.save(out)
    if args.plot:
        from trustfed.eval.plots import plot_run

        plot_run(out)
    s = h.summary
    log.info(
        "done: final acc=%.4f f1=%.4f comm=%.2fMB energy=%.0fJ MIA-AUC=%.3f -> %s",
        s["final_accuracy"],
        s["final_f1"],
        s["total_comm_mb"],
        s["total_energy_j"],
        s["membership_inference_auc"],
        out,
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cfgs = []
    for path in args.configs:
        cfg = load_config(path, args.set)
        if cfg.name == "default" and Path(path).stem != "default":
            cfg = cfg.override({"name": Path(path).stem})
        cfgs.append(cfg)
    names = [c.name for c in cfgs]
    if len(set(names)) != len(names):
        raise SystemExit(f"config names must be unique, got {names}")
    compare_configs(cfgs, args.out, progress=not args.quiet)
    from trustfed.eval.plots import plot_comparison

    plot_comparison(args.out)
    log.info("comparison written to %s", args.out)
    print((Path(args.out) / "comparison.md").read_text())  # noqa: T201 - user-facing table
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    from trustfed.eval.plots import plot_comparison, plot_run

    res = Path(args.results)
    if (res / "summary.json").exists():
        files = plot_run(res)
    else:
        files = plot_comparison(res)
    for f in files:
        log.info("wrote %s", f)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trustfed",
        description="TrustFed-IoV: secure, trust- and energy-aware hierarchical federated learning for IoV.",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run one experiment")
    r.add_argument("--config", "-c", default=None, help="YAML config (defaults if omitted)")
    r.add_argument(
        "--set",
        "-s",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="override config values, e.g. fl.rounds=5 privacy.dp=true",
    )
    r.add_argument("--out", "-o", default=None, help="output directory (default: <output_dir>/<name>)")
    r.add_argument("--name", default=None, help="experiment name")
    r.add_argument("--plot", action="store_true", help="also render figures")
    r.add_argument("--quiet", "-q", action="store_true", help="no per-round progress lines")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="run several configs and compare them")
    c.add_argument("--configs", nargs="+", required=True)
    c.add_argument(
        "--set",
        "-s",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="overrides applied to every config",
    )
    c.add_argument("--out", "-o", default="results/compare")
    c.add_argument("--quiet", "-q", action="store_true")
    c.set_defaults(func=cmd_compare)

    pl = sub.add_parser("plot", help="render figures for a run or comparison directory")
    pl.add_argument("--results", "-r", required=True)
    pl.set_defaults(func=cmd_plot)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verbose:
        for name in list(logging.root.manager.loggerDict):
            if name.startswith("trustfed"):
                logging.getLogger(name).setLevel(logging.DEBUG)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
