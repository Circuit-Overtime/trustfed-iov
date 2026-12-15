"""Config loading: ``base:`` includes, every shipped YAML, predictor values."""

from pathlib import Path

import pytest
import yaml

from trustfed.config import Config, deep_merge, load_config_dict

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENT_CONFIGS = sorted(p for p in CONFIG_DIR.glob("*.yaml") if p.name != "suites.yaml")


def test_configs_found():
    assert len(EXPERIMENT_CONFIGS) >= 10


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_every_config_loads(path):
    cfg = Config.load(path)
    assert isinstance(cfg, Config)
    raw = yaml.safe_load(path.read_text())
    if "name" in raw:
        assert cfg.name == raw["name"]
    # round-trips through the dataclasses
    assert Config.from_dict(cfg.to_dict()) == cfg


def test_base_is_resolved_and_deep_merged():
    cfg = Config.load(CONFIG_DIR / "attack_gaussian_fedavg.yaml")
    # from attack_gaussian_fedavg.yaml
    assert cfg.security.attack == "gaussian" and cfg.security.malicious_frac == 0.3
    # from baseline_fedavg.yaml (its base)
    assert cfg.security.selection == "random" and cfg.security.aggregation == "fedavg"
    assert cfg.sim.predictor == "off"
    # from default.yaml (base of the base), not overwritten by the partial sim section
    assert cfg.sim.num_vehicles == 40 and cfg.fl.rounds == 30


def test_base_relative_to_including_file(tmp_path):
    sub = tmp_path / "nested"
    sub.mkdir()
    (tmp_path / "root.yaml").write_text("name: root\nfl:\n  rounds: 7\n  lr: 0.1\n")
    (sub / "child.yaml").write_text("base: ../root.yaml\nname: child\nfl:\n  rounds: 3\n")
    cfg = Config.load(sub / "child.yaml")
    assert (cfg.name, cfg.fl.rounds, cfg.fl.lr) == ("child", 3, 0.1)
    assert "base" not in load_config_dict(sub / "child.yaml")


def test_circular_base_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ValueError, match="circular"):
        Config.load(tmp_path / "a.yaml")


def test_deep_merge():
    assert deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3}, "c": 4}) == {
        "a": {"x": 1, "y": 3},
        "b": 1,
        "c": 4,
    }


def test_suite_variants_build():
    """Every variant of configs/suites.yaml is a valid override of its base."""
    suites = yaml.safe_load((CONFIG_DIR / "suites.yaml").read_text())
    for spec in suites.values():
        base = Config.load(CONFIG_DIR / spec["base"])
        for overrides in spec["variants"].values():
            base.override(overrides or {})
    sel = suites["selection"]["variants"]
    assert Config().override(sel["trust_energy_no_predictor"]).sim.predictor == "off"
    assert Config().override(sel["trust_energy_cv"]).sim.predictor == "cv"
