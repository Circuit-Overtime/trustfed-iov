"""Tests for the vehicular network simulation (trustfed.sim)."""

from __future__ import annotations

import numpy as np
import pytest

from trustfed.config import SimConfig
from trustfed.sim import (
    ChannelModel,
    EnergyModel,
    MobilityModel,
    MobilityPredictor,
    NetworkSimulator,
    mobility_stability,
)
from trustfed.types import TxResult, VehicleState


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.fixture(scope="module")
def trajectories():
    cfg = SimConfig()
    train = MobilityModel(cfg, rng(1))
    train.step(60)
    test = MobilityModel(cfg, rng(2))
    test.step(40)
    return train.trajectories(), test.trajectories()


# ------------------------------------------------------------------ mobility
def test_mobility_shapes_and_bounds():
    cfg = SimConfig()
    m = MobilityModel(cfg, rng())
    assert m.rsu_pos.shape == (cfg.num_rsus, 2)
    assert m.rsu_to_edge.shape == (cfg.num_rsus,)
    assert set(m.rsu_to_edge.tolist()) == set(range(cfg.num_edges))
    # RSUs sit on grid intersections and are distinct
    assert np.allclose(m.rsu_pos % cfg.block_size, 0)
    assert len({tuple(p) for p in m.rsu_pos}) == cfg.num_rsus
    m.step(30)
    pos, vel = m.positions(), m.velocities()
    assert pos.shape == vel.shape == (cfg.num_vehicles, 2)
    assert (pos >= 0).all() and (pos <= cfg.area_size).all()
    # Manhattan: every vehicle is on a street (one coordinate on a grid line)
    on_street = np.isclose(
        np.minimum(pos % cfg.block_size, cfg.block_size - pos % cfg.block_size), 0, atol=1e-6
    )
    assert on_street.any(axis=1).all()
    speed = np.linalg.norm(vel, axis=1)
    assert (speed >= cfg.speed_min - 1e-9).all() and (speed <= cfg.speed_max + 1e-9).all()
    assert m.trajectories().shape == (cfg.num_vehicles, 31, 4)
    assert m.history(3, 5).shape == (5, 4)
    assert m.history(3, 100).shape == (100, 4)  # front-padded


def test_mobility_deterministic():
    cfg = SimConfig()
    a, b = MobilityModel(cfg, rng(7)), MobilityModel(cfg, rng(7))
    a.step(25)
    b.step(25)
    np.testing.assert_array_equal(a.trajectories(), b.trajectories())
    np.testing.assert_array_equal(a.rsu_pos, b.rsu_pos)
    c = MobilityModel(cfg, rng(8))
    c.step(25)
    assert not np.allclose(a.positions(), c.positions())


def test_nearest_rsu_coverage():
    cfg = SimConfig()
    m = MobilityModel(cfg, rng())
    j, d = m.nearest_rsu(m.rsu_pos[2] + np.array([10.0, 0.0]))
    assert j == 2 and d == pytest.approx(10.0)
    far = np.array([cfg.area_size * 5, cfg.area_size * 5])
    j, d = m.nearest_rsu(far)
    assert j == -1 and d > cfg.rsu_range


# ------------------------------------------------------------------- channel
def test_channel_monotone_and_range():
    cfg = SimConfig()
    ch = ChannelModel(cfg, rng())
    d = np.array([10.0, 100.0, 300.0, 1000.0])
    snr = ch.snr_db(d, shadowing=False)
    assert np.all(np.diff(snr) < 0)
    rate = ch.data_rate(d)
    assert rate[0] >= rate[1] > rate[2] > 0 and rate[3] == 0
    assert rate.max() <= cfg.max_rate_bps  # Shannon rate capped at the top V2X PHY rate
    uncapped = ChannelModel(SimConfig(max_rate_bps=0.0), rng()).data_rate(d)
    assert uncapped[0] > cfg.max_rate_bps and uncapped[2] == pytest.approx(rate[2])
    p = ch.packet_success_prob(d)
    assert np.all((p >= 0) & (p <= 1)) and p[0] > p[2] and p[3] == 0
    assert isinstance(ch.data_rate(50.0), float)
    # shadowing adds randomness around the mean
    s = ch.snr_db(np.full(2000, 100.0))
    assert abs(s.mean() - ch.snr_db(100.0, shadowing=False)) < 0.5 and s.std() > 1


# -------------------------------------------------------------------- energy
def test_energy_model():
    cfg = SimConfig()
    e = EnergyModel(cfg, 10, rng())
    assert e.cpu_freq.shape == (10,)
    b = e.batteries()
    assert ((b >= cfg.battery_init_min) & (b <= cfg.battery_init_max)).all()
    j = e.train_energy(0, 200, 1, 20_000)
    assert 0 < j < cfg.battery_capacity_j / 20  # tens of rounds per battery
    # training is a meaningful share compared with the idle draw of one round
    assert j > 0.2 * e.idle_power[0] * cfg.round_duration
    assert e.train_energy(0, 400, 1, 20_000) == pytest.approx(2 * j)
    assert e.tx_energy(0, 100_000, 10e6) > 0 and e.tx_energy(0, 100_000, 0.0) == 0
    before = e.battery(0)
    e.consume(0, j)
    assert e.battery(0) < before
    assert e.total_consumed() == pytest.approx(j)
    e.consume(1, 1e12)
    assert e.battery(1) == 0 and not e.alive()[1] and e.alive()[0]


# ------------------------------------------------------------------- network
def test_network_states_and_determinism():
    cfg = SimConfig()
    nets = [NetworkSimulator(cfg, rng(3)) for _ in range(2)]
    results = []
    for net in nets:
        assert (net.num_vehicles, net.num_rsus, net.num_edges) == (
            cfg.num_vehicles,
            cfg.num_rsus,
            cfg.num_edges,
        )
        net.advance(cfg.round_duration)
        states = net.vehicle_states()
        assert len(states) == cfg.num_vehicles and isinstance(states[0], VehicleState)
        for s in states:
            assert (s.rsu_id >= 0) == (s.edge_id >= 0) == (s.data_rate > 0)
        res = [net.transmit(s.vid, 50_000) for s in states if s.rsu_id >= 0]
        results.append([(r.success, r.latency_s, r.packets_sent) for r in res])
    assert results[0] == results[1]


def test_transmit_success_and_stats():
    cfg = SimConfig()
    net = NetworkSimulator(cfg, rng(0))
    vid = 0
    net.mobility.pos[vid] = net.mobility.rsu_pos[0] + np.array([20.0, 0.0])
    res = net.transmit(vid, 60_000, "up", delay_s=0.0)
    assert isinstance(res, TxResult)
    assert res.success and res.packets_delivered == 40 and res.packets_sent >= 40
    assert 0 < res.latency_s < 1 and res.energy_j > 0
    st = net.stats()
    assert st["bytes_up"] == 60_000 and st["avg_latency_s"] > 0 and st["throughput_bps"] > 0
    # goodput over the round's simulated duration (no advance -> round_duration)
    assert st["throughput_bps"] == pytest.approx(60_000 * 8 / cfg.round_duration)
    assert 0 < st["phy_rate_bps"] <= cfg.max_rate_bps
    assert st["bytes_on_air"] == res.packets_sent * cfg.packet_size_bytes
    assert st["v2i_pdr"] == 1.0
    assert set(st) >= {
        "pdr",
        "v2i_pdr",
        "avg_latency_s",
        "throughput_bps",
        "phy_rate_bps",
        "bytes_on_air",
        "bytes_up",
        "bytes_down",
        "energy_j",
        "alive",
    }
    net.reset_round_stats()
    assert net.stats()["bytes_up"] == 0


def test_transmit_fails_out_of_coverage():
    cfg = SimConfig()
    net = NetworkSimulator(cfg, rng(0))
    m = net.mobility
    # find a point farther than rsu_range from every RSU
    grid = np.stack(np.meshgrid(np.arange(0, cfg.area_size, 25.0), [0.0]), -1).reshape(-1, 2)
    far = grid[m.rsu_distances(grid).min(1) > cfg.rsu_range + 50][0]
    m.pos[0] = far
    before = net.reliability(0)
    res = net.transmit(0, 10_000, delay_s=0.0)
    assert not res.success and res.packets_delivered == 0
    assert net.reliability(0) < before
    # a vehicle that drives out of coverage during a (long) transfer also fails
    m.pos[1] = m.rsu_pos[0]
    m.speed[1] = cfg.speed_max
    res = net.transmit(1, 10_000, delay_s=cfg.rsu_range / cfg.speed_max + 1.0)
    assert not res.success


def test_failed_transfer_counts_packets_delivered_before_failure():
    cfg = SimConfig()
    net = NetworkSimulator(cfg, rng(0))
    m = net.mobility
    # start just inside coverage, driving straight away from the RSU: a 4 MB
    # transfer (>= 1.2 s at 27 Mbit/s) leaves coverage part-way through
    vel = m.velocities()[0]
    assert np.linalg.norm(vel) > 0
    m.pos[0] = m.rsu_pos[0] + vel / np.linalg.norm(vel) * (cfg.rsu_range - 5.0)
    nbytes = 4_000_000
    res = net.transmit(0, nbytes, delay_s=0.0)
    st = net.stats()
    n_pkts = -(-nbytes // cfg.packet_size_bytes)
    assert not res.success
    assert 0 <= res.packets_delivered < n_pkts
    assert res.packets_sent >= res.packets_delivered
    assert st["v2i_pdr"] == pytest.approx(res.packets_delivered / n_pkts)
    assert st["bytes_on_air"] == res.packets_sent * cfg.packet_size_bytes
    assert st["throughput_bps"] == 0.0  # nothing completed -> no goodput
    assert res.packets_delivered > 0  # packets delivered while still in coverage count


def test_train_time_and_energy_are_consistent():
    cfg = SimConfig()
    e = EnergyModel(cfg, 4, rng())
    t = e.train_time(0, 240, 1, 20_932)
    assert 1.0 < t < 15.0  # seconds, comparable to the 10 s round
    e.train_energy(0, 240, 1, 20_932)
    assert e.pending_compute_s[0] == pytest.approx(t)


def test_transmit_fails_when_battery_dead():
    cfg = SimConfig()
    net = NetworkSimulator(cfg, rng(0))
    net.mobility.pos[0] = net.mobility.rsu_pos[0]
    net.energy.consume(0, 1e12)
    assert not net.transmit(0, 10_000, delay_s=0.0).success


def test_energy_decreases_over_time():
    cfg = SimConfig()
    net = NetworkSimulator(cfg, rng(0))
    b0 = net.energy.batteries().copy()
    net.advance(30)
    assert (net.energy.batteries() < b0).all()
    assert net.stats()["energy_j"] > 0


def test_misbehaving_forward_less():
    cfg = SimConfig()
    net = NetworkSimulator(cfg, rng(0))
    bad = [0, 1, 2, 3]
    net.set_misbehaving(bad, 0.2)
    net.advance(60)
    fr = np.array([net.forwarding_ratio(v) for v in range(cfg.num_vehicles)])
    good = np.setdiff1d(np.arange(cfg.num_vehicles), bad)
    assert fr[bad].mean() < 0.4 < 0.8 < fr[good].mean()
    assert ((fr >= 0) & (fr <= 1)).all()
    assert net.stats()["v2v_pdr"] < 0.95


# ----------------------------------------------------------------- predictor
@pytest.mark.parametrize("kind", ["gru", "lstm", "transformer"])
def test_predictor_beats_constant_velocity(trajectories, kind):
    train, test = trajectories
    cv = MobilityPredictor("none", history=5)
    cv.fit(train)
    p = MobilityPredictor(kind, history=5, hidden=32, seed=0)
    mse = p.fit(train, epochs=20)
    assert np.isfinite(mse)
    hist = np.concatenate([test[:, i : i + 5] for i in range(0, 25, 5)])
    fut = np.concatenate([test[:, i + 5 : i + 15, :2] for i in range(0, 25, 5)])
    pred = p.predict(hist, 10)
    assert pred.shape == (len(hist), 10, 2)
    err, err_cv = ((pred - fut) ** 2).mean(), ((cv.predict(hist, 10) - fut) ** 2).mean()
    assert err <= err_cv * 1.05
    assert p.predict(hist[:3], 15).shape == (3, 15, 2)  # beyond the trained horizon


def test_predictor_deterministic(trajectories):
    train, test = trajectories
    a, b = MobilityPredictor("gru", seed=3), MobilityPredictor("gru", seed=3)
    assert a.fit(train, epochs=3) == b.fit(train, epochs=3)
    np.testing.assert_array_equal(a.predict(test[:, :5], 5), b.predict(test[:, :5], 5))


def test_dwell_and_stability():
    p = MobilityPredictor("none", history=3)
    # vehicle at x=0 moving +x at 10 m/s towards / through an RSU at the origin
    hist = np.array([[[-20.0, 0, 10, 0], [-10.0, 0, 10, 0], [0.0, 0, 10, 0]]])
    assert p.dwell_steps(hist, np.zeros(2), 35.0, 10)[0] == 3
    assert p.dwell_steps(hist, np.zeros(2), 1000.0, 10)[0] == 10
    assert p.dwell_steps(hist, np.array([500.0, 0]), 100.0, 10)[0] == 0
    two = np.concatenate([hist, hist])
    assert p.dwell_steps(two, np.array([[0.0, 0], [500, 0]]), 35.0, 10).tolist() == [3, 0]
    s = mobility_stability(np.array([0, 5, 10, 12]), 10)
    np.testing.assert_allclose(s, [0, 0.5, 1, 1])
    with pytest.raises(ValueError):
        MobilityPredictor("rnn")


def test_predictor_cv_kind_and_legacy_alias(trajectories):
    train, test = trajectories
    cv, legacy = MobilityPredictor("cv", history=5), MobilityPredictor("none", history=5)
    assert cv.kind == legacy.kind == "cv"
    cv.fit(train)
    legacy.fit(train)
    np.testing.assert_array_equal(cv.predict(test[:, :5], 5), legacy.predict(test[:, :5], 5))
    assert cv.model is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("gru", "gru"), ("cv", "cv"), ("off", "off"), ("none", "off"), (False, "off"), ("LSTM", "lstm")],
)
def test_sim_config_predictor_values(value, expected):
    assert SimConfig(predictor=value).predictor == expected


def test_sim_config_rejects_unknown_predictor():
    with pytest.raises(ValueError):
        SimConfig(predictor="kalman")
