"""Experiment runner: the full TrustFed-IoV round loop.

One global round follows the system architecture

    vehicle layer -> trust evaluation -> energy estimation -> client selection
    -> local training -> secure aggregation -> edge server -> global aggregation
    -> cloud

See :class:`Experiment` for the detailed pipeline and
:mod:`trustfed.core.hierarchy` for the aggregation tiers.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trustfed.config import Config
from trustfed.core.hierarchy import (
    MIN_SECURE_GROUP,
    SKETCH_DIM,
    CloudServer,
    Contribution,
    EdgeResult,
    EdgeServer,
    RSUNode,
)
from trustfed.eval import metrics as M
from trustfed.types import ClientUpdate, RoundMetrics, TxResult
from trustfed.utils import get_flat_params, get_logger, num_params, set_flat_params, set_seed

log = get_logger("trustfed.runner")

TRUST_FORGIVENESS = 0.03  # per-round recovery rate of unobserved vehicles

SCALAR_FIELDS = [f.name for f in fields(RoundMetrics) if f.name != "extra"]


# =========================================================================== History
class History:
    """Per-round metrics, trust trajectories and the run summary."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rounds: list[RoundMetrics] = []
        self.trust: list[list[float]] = []  # (rounds, V)
        self.malicious: list[int] = []
        self.summary: dict[str, Any] = {}

    # ---------------------------------------------------------------- views
    def curve(self, name: str) -> list[float]:
        return [getattr(r, name) for r in self.rounds]

    def to_frame_dict(self) -> dict[str, list]:
        """Column-oriented dict (``pandas.DataFrame(h.to_frame_dict())`` works)."""
        cols: dict[str, list] = {k: [] for k in SCALAR_FIELDS}
        extra_keys: list[str] = []
        for r in self.rounds:
            for k, v in r.extra.items():
                if np.isscalar(v) and k not in extra_keys:
                    extra_keys.append(k)
        for k in extra_keys:
            cols[k] = []
        for r in self.rounds:
            for k in SCALAR_FIELDS:
                cols[k].append(getattr(r, k))
            for k in extra_keys:
                cols[k].append(r.extra.get(k, float("nan")))
        return cols

    def set_clean_reference(self, clean_accuracy: float) -> None:
        """Fill ``attack_resilience`` (last-5-round mean accuracy, attacked / clean)."""
        if self.summary:
            self.summary["clean_accuracy"] = float(clean_accuracy)
            acc = self.summary.get("final_accuracy_last5", self.summary["final_accuracy"])
            self.summary["attack_resilience"] = M.attack_resilience(acc, clean_accuracy)
            if self.summary.get("poisoning_success_rate") is None and self.summary.get("config", {}).get(
                "attack", "none"
            ) not in (None, "none"):
                # untargeted attacks: success = relative accuracy drop against the clean run
                self.summary["poisoning_success_rate"] = 1.0 - self.summary["attack_resilience"]

    # ---------------------------------------------------------------- io
    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cols = self.to_frame_dict()
        with open(out / "metrics.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(list(cols))
            for row in zip(*cols.values()):
                w.writerow(row)
        if self.trust:
            with open(out / "trust.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["round"] + [f"v{i}" for i in range(len(self.trust[0]))])
                for i, row in enumerate(self.trust):
                    w.writerow([i + 1] + [f"{x:.5f}" for x in row])
        with open(out / "summary.json", "w") as fh:
            json.dump(_jsonable(self.summary), fh, indent=2)
        self.cfg.save(out / "config.yaml")
        return out

    @classmethod
    def load(cls, out_dir: str | Path) -> History:
        """Re-load a saved run (metrics + summary + trust) for plotting."""
        out = Path(out_dir)
        h = cls(Config.load(out / "config.yaml"))
        with open(out / "summary.json") as fh:
            h.summary = json.load(fh)
        h.malicious = list(h.summary.get("malicious_vehicles", []))
        with open(out / "metrics.csv") as fh:
            for row in csv.DictReader(fh):
                kw: dict[str, Any] = {}
                extra: dict[str, Any] = {}
                for k, v in row.items():
                    val = _num(v)
                    if k in SCALAR_FIELDS:
                        kw[k] = val
                    else:
                        extra[k] = val
                kw["round"] = int(kw["round"])
                h.rounds.append(RoundMetrics(**kw, extra=extra))
        tpath = out / "trust.csv"
        if tpath.exists():
            with open(tpath) as fh:
                rd = csv.reader(fh)
                next(rd)
                h.trust = [[float(x) for x in row[1:]] for row in rd]
        return h


def _num(v: str) -> Any:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# =========================================================================== Experiment
class Experiment:
    """Simulate TrustFed-IoV (or a baseline) end to end.

    Setup
    -----
    synthetic IoV dataset -> root (clean, cloud-side) split -> non-IID partition
    over vehicles -> model -> vehicular network simulator -> adversaries (data /
    update poisoning, selfish forwarding) -> mobility predictor warm-up ->
    trust, selection, compression, privacy and server-algorithm modules.

    Round
    -----
    1. ``advance`` the network and read vehicle states;
    2. eligibility (alive, covered, battery >= ``sim.min_battery``), predicted
       mobility stability, energy score, trust -> ``ClientSelector.select``;
    3. per participant: download (may fail), local training (free riders
       fabricate), attack hook, DP clip+noise, compression / adaptive skipping,
       upload (may fail; full update, or sketch under secure aggregation);
    4. edge servers: model quality vs. the root reference, trust update,
       trust-weighted / robust (optionally secure) aggregation, ``edge_rounds``
       times; in flat mode one aggregation point at the cloud;
    5. cloud: ``ServerAlgorithm.aggregate`` of the edge models, evaluation and
       metrics.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.history = History(cfg)
        self._setup_done = False

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        from trustfed.data.iov_dataset import make_iov_dataset
        from trustfed.data.partition import data_quality, partition
        from trustfed.fl.algorithms import get_algorithm
        from trustfed.fl.client import LocalTrainer
        from trustfed.models.nets import build_model
        from trustfed.security.attacks import get_attack
        from trustfed.security.compression import AdaptiveFrequency, Compressor
        from trustfed.security.privacy import RDPAccountant
        from trustfed.security.selection import ClientSelector
        from trustfed.security.trust import TrustEvaluator
        from trustfed.sim.network import NetworkSimulator

        cfg = self.cfg
        self.rng = set_seed(cfg.seed)
        self.torch_gen = torch.Generator().manual_seed(cfg.seed)
        C = cfg.data.num_classes

        # ---- data
        Xtr, ytr, self.X_test, self.y_test = make_iov_dataset(cfg.data, cfg.seed)
        perm = self.rng.permutation(len(ytr))
        n_root = min(cfg.data.root_samples, len(ytr) // 10)
        root_idx, rest = perm[:n_root], perm[n_root:]
        self.root_X, self.root_y = Xtr[root_idx], ytr[root_idx]
        Xtr, ytr = Xtr[rest], ytr[rest]
        V = cfg.sim.num_vehicles
        parts = partition(ytr, V, cfg.data.partition, cfg.data.dirichlet_alpha, self.rng)
        self.client_X = [Xtr[p] for p in parts]
        self.client_y = [ytr[p] for p in parts]
        self.max_samples = max(len(p) for p in parts)

        # ---- model
        self.model = build_model(cfg.fl.model, Xtr.shape[2], Xtr.shape[1], C, seed=cfg.seed)
        self.dim = num_params(self.model)
        self.global_vec = get_flat_params(self.model)

        # ---- network
        self.net = NetworkSimulator(cfg.sim, self.rng)
        self.num_edges = int(self.net.num_edges)

        # ---- adversaries
        sec = cfg.security
        n_mal = int(round(sec.malicious_frac * V)) if sec.attack != "none" else 0
        self.malicious = np.zeros(V, dtype=bool)
        if n_mal > 0:
            self.malicious[self.rng.choice(V, n_mal, replace=False)] = True
        self.attack = get_attack(sec.attack, C, sec.attack_scale)
        mal_ids = [int(v) for v in np.flatnonzero(self.malicious)]
        for v in mal_ids:
            self.client_X[v], self.client_y[v] = self.attack.poison_data(
                self.client_X[v], self.client_y[v], self.rng
            )
        if mal_ids:
            self.net.set_misbehaving(mal_ids, sec.selfish_forwarding)
        self.history.malicious = mal_ids
        # reported data quality D_i (free riders over-claim)
        self.dq = np.array([data_quality(y, C, self.max_samples) for y in self.client_y], dtype=float)
        if getattr(self.attack, "is_free_rider", False):
            self.dq[self.malicious] = 1.0

        # ---- mobility prediction (warm-up trajectory)
        self.horizon = max(1, int(round(cfg.sim.round_duration / cfg.sim.dt)))
        self.predictor = None
        # the warm-up drive is the same for every configuration, so runs with and without
        # mobility awareness start from identical network states
        self.net.advance(60.0)
        if cfg.sim.predictor != "off":
            from trustfed.sim.predictor import MobilityPredictor

            self.predictor = MobilityPredictor(
                kind=cfg.sim.predictor,
                history=cfg.sim.predictor_history,
                seed=cfg.seed,
                area_size=cfg.sim.area_size,
            )
            mse = self.predictor.fit(self.net.mobility.trajectories(), epochs=15)
            log.debug("mobility predictor %s fitted, mse=%.4f", cfg.sim.predictor, mse)
        self.net.reset_round_stats()

        # ---- modules
        self.trust = TrustEvaluator(V, sec.trust_weights, ema=sec.trust_ema)
        if sec.selection != "random" and sec.trust_threshold >= self.trust.init:
            raise ValueError(
                f"security.trust_threshold={sec.trust_threshold} must be below the initial trust "
                f"{self.trust.init}, otherwise no vehicle can ever be selected"
            )
        self.selector = ClientSelector(sec, self.rng)
        self.compressor = Compressor(cfg.compression, seed=cfg.seed)
        self.adaptive = (
            AdaptiveFrequency(cfg.compression.adaptive_threshold) if cfg.compression.adaptive_freq else None
        )
        self.accountant = (
            # q = 1: trust/energy-weighted selection is not uniform subsampling, so no
            # privacy amplification by subsampling is claimed (conservative accounting)
            RDPAccountant(cfg.privacy.dp_noise, 1.0) if cfg.privacy.dp else None
        )
        n_agg = self.n_agg = self.num_edges if cfg.fl.hierarchical else V
        # FedDyn's server state is defined over all N vehicles (the edges report the sum of
        # their accepted deltas); SCAFFOLD's c_delta is pre-scaled by the edges (c_scale)
        n_algo = V if cfg.fl.algorithm == "feddyn" else n_agg
        self.algorithm = get_algorithm(cfg.fl.algorithm, cfg.fl, self.dim, num_clients=n_algo)
        if cfg.fl.algorithm == "scaffold" and (cfg.privacy.dp or cfg.privacy.secure_agg):
            log.warning(
                "SCAFFOLD control variates are uploaded in plaintext and are not covered by "
                "the DP / secure-aggregation guarantees"
            )
        self.trainer = LocalTrainer(cfg.fl, cfg.device)
        self.cloud = CloudServer(cfg, self.model, self.algorithm, self.trainer, self.root_X, self.root_y)
        rsu_to_edge = np.asarray(self.net.mobility.rsu_to_edge)
        self.edges = {
            e: EdgeServer(
                e,
                cfg,
                self.trust,
                {int(r): RSUNode(int(r), e) for r in np.flatnonzero(rsu_to_edge == e)},
                c_scale=n_agg / V,
            )
            for e in range(self.num_edges)
        }
        self.flat_edge = EdgeServer(-1, cfg, self.trust, {}, c_scale=1.0)
        self.client_state: list[dict] = [{} for _ in range(V)]
        # per-vehicle state after local training; committed only once the update is accepted
        self._pending_state: dict[int, dict] = {}
        self._train_time: dict[int, float] = {}
        self.selected_counts = np.zeros(V)
        self._energy_mark = float(self.net.energy.total_consumed())
        self._operational_at_start = int(
            (
                np.asarray(self.net.energy.alive(), dtype=bool)
                & (np.asarray(self.net.energy.batteries()) >= cfg.sim.min_battery)
            ).sum()
        )
        self._setup_done = True

    # ------------------------------------------------------------------ helpers
    def _stability(self, states) -> np.ndarray:
        V = len(states)
        stab = np.ones(V)
        covered = [s.vid for s in states if s.rsu_id >= 0]
        if self.predictor is None or not covered:
            return stab
        k = self.cfg.sim.predictor_history
        hist = np.stack([self.net.mobility.history(v, k) for v in covered]).astype(np.float32)
        rsu_pos = np.asarray(self.net.mobility.rsu_pos)[[states[v].rsu_id for v in covered]]
        from trustfed.sim.predictor import mobility_stability

        dwell = self.predictor.dwell_steps(hist, rsu_pos, self.cfg.sim.rsu_range, self.horizon)
        stab[covered] = np.asarray(mobility_stability(np.asarray(dwell), self.horizon), dtype=float)
        stab[[s.vid for s in states if s.rsu_id < 0]] = 0.0
        return stab

    def _local_update(self, vid: int, start_vec: torch.Tensor) -> ClientUpdate:
        cfg = self.cfg
        if self.malicious[vid] and getattr(self.attack, "is_free_rider", False):
            # free rider: no training, fabricated update, over-claimed sample count
            fake = self.attack.poison_update(torch.zeros(self.dim), self.rng)
            steps = max(1, cfg.fl.local_epochs * math.ceil(len(self.client_y[vid]) / cfg.fl.batch_size))
            claimed = self.attack.claimed_samples(len(self.client_y[vid]))
            return ClientUpdate(vid, fake.float(), claimed, 0.0, steps, malicious=True)
        state = dict(self.client_state[vid])
        upd = self.trainer.train(
            self.model,
            start_vec,
            self.client_X[vid],
            self.client_y[vid],
            state,
            self.algorithm.state,
            self.rng,
        )
        self._pending_state[vid] = state
        upd.vid = vid
        upd.malicious = bool(self.malicious[vid])
        self.net.energy.consume(
            vid,
            self.net.energy.train_energy(vid, len(self.client_y[vid]), cfg.fl.local_epochs, self.dim),
        )
        self._train_time[vid] = self._train_time.get(vid, 0.0) + self._last_train_time(vid)
        if self.malicious[vid]:
            upd.delta = self.attack.poison_update(upd.delta, self.rng).float()
        return upd

    def _last_train_time(self, vid: int) -> float:
        """Local training time (s) of the last :meth:`EnergyModel.train_energy` call."""
        pending = getattr(self.net.energy, "pending_compute_s", None)
        if pending is None:
            return 0.0
        try:
            return float(pending[vid])
        except (KeyError, IndexError, TypeError):
            return 0.0

    # ------------------------------------------------------------------ round
    def run_round(self, r: int) -> RoundMetrics:
        from trustfed.fl.evaluate import evaluate
        from trustfed.security.energy_aware import eligible, energy_score
        from trustfed.security.privacy import clip_and_noise
        from trustfed.security.trust import participation_ratio

        cfg = self.cfg
        t0 = time.time()
        V = cfg.sim.num_vehicles
        hier = cfg.fl.hierarchical
        edge_rounds = max(1, cfg.fl.edge_rounds) if hier else 1
        self.net.reset_round_stats()
        txs: list[TxResult] = []
        up_bytes = down_bytes = 0

        # 1. vehicle layer
        self.net.advance(cfg.sim.round_duration / edge_rounds)
        states = self.net.vehicle_states()
        battery = np.array([s.battery for s in states], dtype=float)
        alive = np.array([s.alive for s in states], dtype=bool)
        covered = np.array([s.rsu_id >= 0 for s in states], dtype=bool)
        ok = alive & covered & np.asarray(eligible(battery, cfg.sim.min_battery), dtype=bool)
        candidates = np.flatnonzero(ok)

        # 2-3. trust, mobility stability, energy
        stab = self._stability(states)
        cpu = np.array([s.cpu_freq for s in states], dtype=float)
        snr = np.array([s.snr_db for s in states], dtype=float)
        energy = np.asarray(energy_score(battery, cpu, stab, snr), dtype=float)
        trust = np.asarray(self.trust.scores(), dtype=float)

        # 4. client selection
        k = min(len(candidates), math.ceil(cfg.fl.clients_per_round * len(candidates)))
        if k > 0:
            selected = np.asarray(
                self.selector.select(candidates, k, trust[candidates], energy[candidates], stab[candidates]),
                dtype=int,
            )
        else:
            selected = np.zeros(0, dtype=int)
        self.selected_counts[selected] += 1
        # participation relative to the fleet-wide selection rate observed so far
        rate = float(self.selected_counts.sum()) / max(V * r, 1)
        participation = np.asarray(participation_ratio(self.selected_counts, r, rate), dtype=float)
        assign = {int(v): (states[v].edge_id if hier else -1) for v in selected}

        received_all: set[int] = set()
        self._train_time = {}
        vlat: dict[int, float] = {}  # per-vehicle time spent this round (download + train + upload)
        edge_vecs = {e: self.global_vec.clone() for e in set(assign.values())}
        edge_results: dict[int, EdgeResult] = {}
        secure = cfg.privacy.secure_agg

        def uplink(vid: int, nbytes: int) -> TxResult:
            nonlocal up_bytes
            tx = self.net.transmit(vid, int(nbytes), "up")
            txs.append(tx)
            up_bytes += int(nbytes)
            vlat[vid] = vlat.get(vid, 0.0) + float(tx.latency_s)
            return tx

        for er in range(edge_rounds):
            if er > 0:
                self.net.advance(cfg.sim.round_duration / edge_rounds)
            for e, start in edge_vecs.items():
                members = [v for v, ev in assign.items() if ev == e]
                ref = self.cloud.reference(start, self.rng)
                contribs: list[Contribution] = []
                dropped: list[int] = []
                for vid in members:
                    # 5. download the (edge) model
                    tx = self.net.transmit(vid, 4 * self.dim, "down")
                    txs.append(tx)
                    down_bytes += 4 * self.dim
                    vlat[vid] = vlat.get(vid, 0.0) + float(tx.latency_s)
                    if not tx.success:
                        dropped.append(vid)
                        continue
                    upd = self._local_update(vid, start)
                    if cfg.privacy.dp and not self.malicious[vid]:
                        # Gaussian mechanism (clip to C, add noise). With secure aggregation
                        # every released group sum has >= MIN_SECURE_GROUP members, so each
                        # vehicle adds sigma*C/sqrt(MIN_SECURE_GROUP) (distributed DP);
                        # without it each vehicle adds the full sigma*C (local DP).
                        # Malicious vehicles do not follow the protocol (no clipping).
                        sigma_i = cfg.privacy.dp_noise / (math.sqrt(MIN_SECURE_GROUP) if secure else 1.0)
                        upd.delta = clip_and_noise(
                            upd.delta, cfg.privacy.dp_clip, sigma_i, self.torch_gen
                        ).float()
                    payload, nbytes = self.compressor.compress(vid, upd.delta)
                    upd.delta = self.compressor.decompress(payload).float()
                    if self.adaptive is not None and not self.adaptive.should_send(
                        vid, upd.delta, float(snr[vid])
                    ):
                        self.compressor.undelivered(vid)
                        continue  # adaptive frequency: skip this round, not a failure
                    # 6. upload (full update, or JL sketch under secure aggregation);
                    # SCAFFOLD also uploads its control-variate delta (dense float32)
                    first = min(SKETCH_DIM, self.dim) * 4 if secure else nbytes
                    if "c_delta" in upd.extra:
                        first += 4 * self.dim
                    upd.upload_bytes = int(first)
                    tx = uplink(vid, first)
                    if not tx.success:
                        self.compressor.undelivered(vid)
                        dropped.append(vid)
                        continue
                    contribs.append(
                        Contribution(
                            vid,
                            states[vid].rsu_id,
                            upd,
                            float(energy[vid]),
                            float(self.dq[vid]),
                            float(stab[vid]),
                            bool(self.malicious[vid]),
                        )
                    )
                # 7. edge aggregation
                if e < 0:
                    server = self.flat_edge
                else:
                    server = self.edges.setdefault(
                        e, EdgeServer(e, cfg, self.trust, {}, c_scale=self.n_agg / V)
                    )
                res = server.aggregate(
                    contribs,
                    dropped,
                    ref,
                    participation,
                    self.net.forwarding_ratio,
                    self.net.reliability,
                    r * 100 + er,
                    uplink=uplink,
                )
                accepted = {v for v, wt in res.weights.items() if wt > 0} if res.delta is not None else set()
                for c in contribs:
                    if c.vid in accepted and c.vid in self._pending_state:
                        self.client_state[c.vid] = self._pending_state.pop(c.vid)
                    if secure and c.vid not in res.received:
                        self.compressor.undelivered(c.vid)  # lost in phase 2
                self._pending_state.clear()
                prev = edge_results.get(e)
                if res.delta is not None:
                    edge_vecs[e] = start + res.delta.float()
                    received_all.update(res.received)
                    if prev is not None and prev.delta is not None:
                        # several edge rounds: the cloud sees the cumulative regional model;
                        # accumulate the per-round server statistics
                        for key in ("c_delta", "delta_sum"):
                            if key in prev.extra and key in res.extra:
                                res.extra[key] = res.extra[key] + prev.extra[key]
                    edge_results[e] = res
                elif prev is None:
                    edge_results[e] = res

        # trust forgiveness: unobserved vehicles drift back towards the neutral prior so
        # a vehicle that lost trust through network effects (dropped uploads, poor
        # coverage) can be re-evaluated later. Vehicles whose accumulated model-quality
        # evidence is below the quality gate are *not* forgiven: their low trust is
        # backed by rejected updates, not by bad luck on the channel.
        observed = set(int(v) for v in selected)
        prior = 0.5
        for v in range(V):
            t = self.trust.score(v)
            if self.trust.factors(v)["model_quality"] < self.trust.quality_critical:
                continue
            if v not in observed and t < prior:
                self.trust.penalise(v, -TRUST_FORGIVENESS * (prior - t))

        # 8. cloud aggregation
        if hier:
            for e, res in edge_results.items():
                if res.delta is not None:
                    res.delta = edge_vecs[e] - self.global_vec
        new_vec = self.cloud.aggregate(self.global_vec, list(edge_results.values()), flat=not hier)
        if torch.isfinite(new_vec).all():
            self.global_vec = new_vec.detach().float()
        else:
            log.warning("round %d: non-finite global model, update rejected", r)
        set_flat_params(self.model, self.global_vec)

        # ---- metrics
        ev = evaluate(self.model, self.X_test, self.y_test, cfg.data.num_classes)
        if self.accountant is not None:
            self.accountant.step(edge_rounds)
        stats = self.net.stats()
        e_now = float(self.net.energy.total_consumed())
        trust_now = np.asarray(self.trust.scores(), dtype=float)
        mal = self.malicious
        lat = [t.latency_s for t in txs if t.success]
        m = RoundMetrics(
            round=r,
            accuracy=float(ev["accuracy"]),
            precision=float(ev["precision"]),
            recall=float(ev["recall"]),
            f1=float(ev["f1"]),
            loss=float(ev["loss"]),
            num_selected=int(len(selected)),
            num_received=int(len(received_all)),
            num_malicious_selected=int(mal[selected].sum()) if len(selected) else 0,
            num_malicious_received=int(sum(mal[v] for v in received_all)),
            upload_bytes=int(up_bytes),
            download_bytes=int(down_bytes),
            latency_s=float(
                max((vlat.get(v, 0.0) + self._train_time.get(v, 0.0) for v in received_all), default=0.0)
            ),
            pdr=float(stats.get("pdr", 0.0)),
            throughput_bps=float(stats.get("throughput_bps", 0.0)),
            energy_j=e_now - self._energy_mark,
            alive_vehicles=int(np.asarray(self.net.energy.alive()).sum()),
            mean_trust_honest=float(trust_now[~mal].mean()) if (~mal).any() else 0.0,
            mean_trust_malicious=float(trust_now[mal].mean()) if mal.any() else 0.0,
            attack_success_rate=M.attack_success_rate(
                self.model, self.X_test, self.y_test, cfg.security.attack, cfg.data.num_classes
            ),
            epsilon=float(self.accountant.epsilon(cfg.privacy.dp_delta)) if self.accountant else 0.0,
            wall_time_s=time.time() - t0,
            extra={
                "eligible": int(len(candidates)),
                "tx_success_rate": float(np.mean([t.success for t in txs])) if txs else 0.0,
                # operational = alive with enough battery to take part in training
                "operational_vehicles": int(
                    (
                        np.asarray(self.net.energy.alive(), dtype=bool)
                        & (np.asarray(self.net.energy.batteries()) >= cfg.sim.min_battery)
                    ).sum()
                ),
                "transfer_latency_s": float(np.mean(lat)) if lat else 0.0,
                "v2i_pdr": float(stats.get("v2i_pdr", stats.get("pdr", 0.0))),
            },
        )
        self._energy_mark = e_now
        self.history.trust.append(trust_now.tolist())
        return m

    # ------------------------------------------------------------------ run
    def run(self, progress: bool = False) -> History:
        if not self._setup_done:
            self.setup()
        cfg = self.cfg
        t_start = time.time()
        for r in range(1, cfg.fl.rounds + 1):
            m = self.run_round(r)
            self.history.rounds.append(m)
            if progress:
                log.info(
                    "[%s] round %3d/%d acc=%.4f f1=%.4f sel=%d rcv=%d mal_rcv=%d up=%.2fMB "
                    "trust(h/m)=%.2f/%.2f alive=%d %.1fs",
                    cfg.name,
                    r,
                    cfg.fl.rounds,
                    m.accuracy,
                    m.f1,
                    m.num_selected,
                    m.num_received,
                    m.num_malicious_received,
                    m.upload_bytes / 1e6,
                    m.mean_trust_honest,
                    m.mean_trust_malicious,
                    m.alive_vehicles,
                    m.wall_time_s,
                )
        self.history.summary = self._summary(time.time() - t_start)
        return self.history

    def _summary(self, wall: float) -> dict[str, Any]:
        cfg = self.cfg
        h = self.history
        acc = h.curve("accuracy")
        last = h.rounds[-1] if h.rounds else RoundMetrics(round=0)
        up = int(sum(h.curve("upload_bytes")))
        down = int(sum(h.curve("download_bytes")))
        # membership inference on the final model: train members vs. test non-members
        # members: training data of honest vehicles that actually took part in training
        honest = [
            v for v in range(cfg.sim.num_vehicles) if not self.malicious[v] and self.selected_counts[v] > 0
        ]
        Xm = np.concatenate([self.client_X[v] for v in honest]) if honest else self.root_X
        ym = np.concatenate([self.client_y[v] for v in honest]) if honest else self.root_y
        n = min(1000, len(ym), len(self.y_test))
        im = self.rng.choice(len(ym), n, replace=False)
        it = self.rng.choice(len(self.y_test), n, replace=False)
        mia = M.membership_inference_auc(self.model, Xm[im], ym[im], self.X_test[it], self.y_test[it])
        det = M.detection_metrics(self.trust.scores(), self.malicious, cfg.security.trust_threshold)
        if not self.malicious.any():  # detection is undefined without attackers
            det = {"precision": None, "recall": None, "f1": None}
        op_curve = [int(m.extra.get("operational_vehicles", m.alive_vehicles)) for m in h.rounds]
        op0 = self._operational_at_start
        trust_now = np.asarray(self.trust.scores(), dtype=float)
        return {
            "name": cfg.name,
            "rounds": len(h.rounds),
            "model_params": int(self.dim),
            "final_accuracy": float(last.accuracy),
            "best_accuracy": float(max(acc)) if acc else 0.0,
            "final_accuracy_last5": float(np.mean(acc[-5:])) if acc else 0.0,
            "final_f1_last5": float(np.mean(h.curve("f1")[-5:])) if acc else 0.0,
            "final_precision": float(last.precision),
            "final_recall": float(last.recall),
            "final_f1": float(last.f1),
            "final_loss": float(last.loss),
            "convergence_round": M.convergence_round(acc, cfg.fl.target_accuracy),
            "total_upload_bytes": up,
            "total_download_bytes": down,
            "total_comm_mb": (up + down) / 1e6,
            "comm_overhead_dense_models_per_round": M.communication_overhead(
                up, down, self.dim, len(h.rounds)
            ),
            "total_energy_j": float(sum(h.curve("energy_j"))),
            # network lifetime of the federation: a vehicle is lost once its battery falls
            # below the participation threshold. HND = half of the fleet lost, FND = first
            # vehicle lost (counted against the vehicles operational at the start).
            "network_lifetime": M.network_lifetime(op_curve, op0),
            "first_vehicle_lost": M.network_lifetime(op_curve, op0, 1.0),
            "final_operational": int(op_curve[-1]) if op_curve else 0,
            "first_vehicle_death": M.network_lifetime(h.curve("alive_vehicles"), cfg.sim.num_vehicles, 1.0),
            "final_alive": int(last.alive_vehicles),
            "mean_latency_s": float(np.mean(h.curve("latency_s"))) if h.rounds else 0.0,
            "mean_pdr": float(np.mean(h.curve("pdr"))) if h.rounds else 0.0,
            "mean_v2i_pdr": float(np.mean([m.extra.get("v2i_pdr", m.pdr) for m in h.rounds]))
            if h.rounds
            else 0.0,
            "mean_throughput_bps": float(np.mean(h.curve("throughput_bps"))) if h.rounds else 0.0,
            "mean_received_per_round": float(np.mean(h.curve("num_received"))) if h.rounds else 0.0,
            # targeted attacks (label flipping): fraction of test samples pushed to the
            # attacker's label; untargeted attacks: filled in by set_clean_reference as the
            # relative accuracy drop against the clean run
            "poisoning_success_rate": float(last.attack_success_rate)
            if cfg.security.attack == "label_flip"
            else None,
            "malicious_received_total": int(sum(h.curve("num_malicious_received"))),
            "attack_resilience": None,
            "membership_inference_auc": float(mia),
            "final_epsilon": float(last.epsilon),
            "detection_precision": det["precision"],
            "detection_recall": det["recall"],
            "detection_f1": det["f1"],
            "final_trust_honest": float(trust_now[~self.malicious].mean())
            if (~self.malicious).any()
            else None,
            "final_trust_malicious": float(trust_now[self.malicious].mean())
            if self.malicious.any()
            else None,
            "malicious_vehicles": [int(v) for v in np.flatnonzero(self.malicious)],
            "wall_time_s": float(wall),
            "config": {
                "algorithm": cfg.fl.algorithm,
                "model": cfg.fl.model,
                "selection": cfg.security.selection,
                "aggregation": cfg.security.aggregation,
                "attack": cfg.security.attack,
                "malicious_frac": cfg.security.malicious_frac,
                "compression": cfg.compression.method,
                "dp": cfg.privacy.dp,
                "secure_agg": cfg.privacy.secure_agg,
                "hierarchical": cfg.fl.hierarchical,
                "predictor": cfg.sim.predictor,
            },
        }


def run_experiment(cfg: Config, out_dir: str | Path | None = None, progress: bool = False) -> History:
    """Convenience wrapper: run ``cfg`` and optionally save to ``out_dir``."""
    h = Experiment(cfg).run(progress=progress)
    if out_dir is not None:
        h.save(out_dir)
    return h


__all__ = ["Experiment", "History", "run_experiment"]
