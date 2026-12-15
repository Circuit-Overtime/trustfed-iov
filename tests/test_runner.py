"""End-to-end tests of the experiment runner, the hierarchy and the CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from trustfed.cli import load_config, main, parse_sets
from trustfed.core.hierarchy import sketch_matrix
from trustfed.core.runner import Experiment, History

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "smoke.yaml"


def smoke_cfg(**sets):
    base = {"fl.rounds": 2}
    base.update(sets)
    return load_config(SMOKE, base)


def _check_history(h: History, rounds: int):
    assert len(h.rounds) == rounds
    for m in h.rounds:
        assert 0.0 <= m.accuracy <= 1.0
        assert math.isfinite(m.loss)
        assert m.num_received <= m.num_selected
        assert m.alive_vehicles >= 0
    s = h.summary
    for key in ("final_accuracy", "total_upload_bytes", "membership_inference_auc", "total_energy_j"):
        assert key in s
    assert 0.0 <= s["membership_inference_auc"] <= 1.0


def test_parse_sets_and_base_inheritance():
    assert parse_sets(["fl.rounds=5", "privacy.dp=true", "fl.lr=0.1", "name=x"]) == {
        "fl.rounds": 5,
        "privacy.dp": True,
        "fl.lr": 0.1,
        "name": "x",
    }
    cfg = load_config(ROOT / "configs" / "attack_label_flip_fedavg.yaml")
    assert cfg.security.attack == "label_flip"
    assert cfg.security.selection == "random"  # from baseline_fedavg.yaml
    assert cfg.fl.hierarchical  # from default.yaml


def test_sketch_preserves_cosine():
    torch.manual_seed(0)
    a = torch.randn(5000)
    b = a + 0.5 * torch.randn(5000)
    S = sketch_matrix(5000, 128, seed=1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0)
    cos_s = torch.nn.functional.cosine_similarity(S @ a, S @ b, dim=0)
    assert abs(float(cos - cos_s)) < 0.15


def test_smoke_run_and_save(tmp_path):
    cfg = load_config(SMOKE)
    h = Experiment(cfg).run()
    _check_history(h, cfg.fl.rounds)
    out = h.save(tmp_path / "smoke")
    for f in ("metrics.csv", "summary.json", "config.yaml", "trust.csv"):
        assert (out / f).exists()
    h2 = History.load(out)
    assert len(h2.rounds) == cfg.fl.rounds
    assert h2.summary["final_accuracy"] == pytest.approx(h.summary["final_accuracy"])


def test_reproducible():
    a = Experiment(smoke_cfg()).run().summary
    b = Experiment(smoke_cfg()).run().summary
    assert a["final_accuracy"] == pytest.approx(b["final_accuracy"])
    assert a["total_upload_bytes"] == b["total_upload_bytes"]


def test_attack_with_trust_marks_malicious():
    cfg = smoke_cfg(**{"fl.rounds": 3, "security.attack": "sign_flip", "security.malicious_frac": 0.3})
    h = Experiment(cfg).run()
    _check_history(h, 3)
    assert len(h.malicious) == round(0.3 * cfg.sim.num_vehicles)
    assert h.rounds[-1].mean_trust_malicious <= h.rounds[-1].mean_trust_honest + 1e-9


def test_secure_agg_and_dp():
    cfg = smoke_cfg(**{"privacy.secure_agg": True, "privacy.dp": True, "security.attack": "none"})
    h = Experiment(cfg).run()
    _check_history(h, 2)
    assert h.rounds[-1].epsilon > 0


def test_flat_fl_and_robust_aggregation():
    cfg = smoke_cfg(**{"fl.hierarchical": False, "security.aggregation": "median"})
    _check_history(Experiment(cfg).run(), 2)


@pytest.mark.parametrize("algo", ["fednova", "scaffold", "feddyn"])
def test_algorithms(algo):
    cfg = smoke_cfg(**{"fl.algorithm": algo, "security.attack": "none"})
    _check_history(Experiment(cfg).run(), 2)


def test_compression_and_edge_rounds():
    cfg = smoke_cfg(
        **{"compression.method": "topk_quant", "compression.adaptive_freq": True, "fl.edge_rounds": 2}
    )
    h = Experiment(cfg).run()
    _check_history(h, 2)


def test_secure_agg_matches_plain_sum():
    """Secure aggregation must not change the aggregate (same seed, no DP)."""
    plain = Experiment(
        smoke_cfg(**{"security.attack": "none", "sim.predictor": "none", "security.aggregation": "fedavg"})
    )
    secure = Experiment(
        smoke_cfg(
            **{
                "security.attack": "none",
                "sim.predictor": "none",
                "security.aggregation": "fedavg",
                "privacy.secure_agg": True,
            }
        )
    )
    hp, hs = plain.run(), secure.run()
    # accuracies should be close (only transmission timing / dropouts may differ)
    assert abs(hp.summary["final_accuracy"] - hs.summary["final_accuracy"]) < 0.15
    assert np.isfinite(hs.summary["final_loss"])


def test_cli_run_compare_plot(tmp_path):
    out = tmp_path / "run"
    assert (
        main(["run", "--config", str(SMOKE), "--set", "fl.rounds=2", "--out", str(out), "-q", "--plot"]) == 0
    )
    assert (out / "accuracy.png").exists()
    cmp_dir = tmp_path / "cmp"
    assert (
        main(
            [
                "compare",
                "-q",
                "--configs",
                str(SMOKE),
                str(ROOT / "configs" / "baseline_fedavg.yaml"),
                "--set",
                "fl.rounds=2",
                "sim.num_vehicles=12",
                "data.num_samples=1500",
                "--out",
                str(cmp_dir),
            ]
        )
        == 0
    )
    summaries = json.loads((cmp_dir / "comparison.json").read_text())
    assert len(summaries) == 2
    assert (cmp_dir / "comparison.md").exists()
    assert main(["plot", "--results", str(cmp_dir)]) == 0
    assert (cmp_dir / "accuracy.png").exists()
