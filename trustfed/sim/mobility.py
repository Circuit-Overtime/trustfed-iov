"""Manhattan-grid vehicular mobility.

Vehicles follow the **Manhattan mobility model** (Bai, Sadagopan & Helmy,
"IMPORTANT: a framework to systematically analyze the impact of mobility on
performance of routing protocols for ad hoc networks", INFOCOM 2003): the map
is a square grid of horizontal and vertical streets spaced ``block_size``
metres apart, vehicles drive along streets and at every intersection go
straight with probability 0.5 or turn left / right with probability 0.25
each. A vehicle that would leave the map at a border intersection picks one
of the remaining valid streets (it "bounces"), so every vehicle stays on the
map forever.

Speeds follow a mean-reverting random walk around a per-vehicle cruising
speed drawn uniformly from ``[speed_min, speed_max]``, which reproduces the
small speed fluctuations of real traffic while keeping the model
reproducible.

Road-side units (RSUs) are placed at grid intersections spread evenly over
the map, and RSUs are partitioned into ``num_edges`` spatial regions, each
served by one edge server.
"""

from __future__ import annotations

import math

import numpy as np

from trustfed.config import SimConfig

#: Unit direction vectors, indexed E, N, W, S. Left turn = ``(d + 1) % 4``,
#: right turn = ``(d + 3) % 4``, U-turn = ``(d + 2) % 4``.
DIRECTIONS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])

#: Probabilities of (straight, left, right) at an intersection.
TURN_PROBS = np.array([0.5, 0.25, 0.25])

#: Standard deviation of the per-second speed perturbation (m/s).
SPEED_SIGMA = 0.6

#: Mean-reversion strength towards the cruising speed (per second).
SPEED_REVERSION = 0.2

_EPS = 1e-6


class MobilityModel:
    """Manhattan-grid mobility for ``cfg.num_vehicles`` vehicles plus RSU layout.

    Parameters
    ----------
    cfg:
        Simulation configuration.
    rng:
        Random generator; the whole trajectory set and RSU layout are a
        deterministic function of its state.

    Attributes
    ----------
    rsu_pos:
        ``(R, 2)`` RSU coordinates (always on grid intersections).
    rsu_to_edge:
        ``(R,)`` edge-server id of every RSU.
    """

    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.block = float(cfg.block_size)
        self.n_lines = int(math.floor(cfg.area_size / self.block + _EPS)) + 1
        if self.n_lines < 2:
            raise ValueError("area_size must be at least one block_size")
        self.extent = (self.n_lines - 1) * self.block  # usable map side length
        self.num_vehicles = int(cfg.num_vehicles)
        self.time = 0.0

        self.rsu_pos = self._place_rsus(int(cfg.num_rsus))
        self.rsu_to_edge = self._cluster_rsus(int(cfg.num_edges))

        v = self.num_vehicles
        self.base_speed = rng.uniform(cfg.speed_min, cfg.speed_max, size=v)
        self.speed = self.base_speed.copy()
        self.pos = np.zeros((v, 2))
        self.dir_idx = np.zeros(v, dtype=np.int64)
        for i in range(v):
            node = rng.integers(0, self.n_lines, size=2)
            valid = self._valid_dirs(node)
            d = int(rng.choice(valid))
            self.dir_idx[i] = d
            offset = rng.uniform(0.0, self.block)
            self.pos[i] = node * self.block + DIRECTIONS[d] * offset
        self._history: list[np.ndarray] = [self._state()]

    # ------------------------------------------------------------- layout
    def _place_rsus(self, num_rsus: int) -> np.ndarray:
        """Spread RSUs over the map on a coarse lattice snapped to intersections."""
        if num_rsus <= 0:
            return np.zeros((0, 2))
        if num_rsus > self.n_lines**2:
            raise ValueError("more RSUs than grid intersections")
        cols = int(math.ceil(math.sqrt(num_rsus)))
        rows = int(math.ceil(num_rsus / cols))
        targets = np.array(
            [
                [(i + 0.5) * self.extent / cols, (j + 0.5) * self.extent / rows]
                for j in range(rows)
                for i in range(cols)
            ]
        )
        pick = np.sort(self.rng.choice(len(targets), size=num_rsus, replace=False))
        chosen: list[tuple[int, int]] = []
        for t in targets[pick]:
            node = tuple(np.clip(np.round(t / self.block), 0, self.n_lines - 1).astype(int))
            if node in chosen:  # collision on very small maps: take the nearest free node
                free = [
                    (a, b) for a in range(self.n_lines) for b in range(self.n_lines) if (a, b) not in chosen
                ]
                node = min(
                    free, key=lambda n: (n[0] * self.block - t[0]) ** 2 + (n[1] * self.block - t[1]) ** 2
                )
            chosen.append(node)
        return np.array(chosen, dtype=float) * self.block

    def _cluster_rsus(self, num_edges: int) -> np.ndarray:
        """Group RSUs into ``num_edges`` regions with k-means (Lloyd) seeded by x-bands."""
        r = len(self.rsu_pos)
        if r == 0:
            return np.zeros(0, dtype=np.int64)
        k = max(1, min(num_edges, r))
        order = np.lexsort((self.rsu_pos[:, 1], self.rsu_pos[:, 0]))
        labels = np.zeros(r, dtype=np.int64)
        for e, idx in enumerate(np.array_split(order, k)):
            labels[idx] = e
        for _ in range(20):
            centres = np.stack([self.rsu_pos[labels == e].mean(0) for e in range(k)])
            d = np.linalg.norm(self.rsu_pos[:, None, :] - centres[None], axis=-1)
            new = d.argmin(1)
            if len(np.unique(new)) < k or np.array_equal(new, labels):
                break
            labels = new
        # relabel so that edge ids increase from west to east
        cx = np.array([self.rsu_pos[labels == e, 0].mean() for e in range(k)])
        remap = np.empty(k, dtype=np.int64)
        remap[np.argsort(cx, kind="stable")] = np.arange(k)
        return remap[labels]

    def _valid_dirs(self, node: np.ndarray) -> list[int]:
        """Directions that keep a vehicle at intersection ``node`` on the map."""
        out = []
        for d in range(4):
            nxt = node + DIRECTIONS[d].astype(int)
            if np.all(nxt >= 0) and np.all(nxt < self.n_lines):
                out.append(d)
        return out

    # ------------------------------------------------------------ dynamics
    def _state(self) -> np.ndarray:
        return np.concatenate([self.pos, self.velocities()], axis=1).copy()

    def _turn(self, i: int) -> None:
        """Choose a new heading for vehicle ``i`` standing on an intersection."""
        node = np.round(self.pos[i] / self.block).astype(int)
        self.pos[i] = node * self.block
        d = int(self.dir_idx[i])
        options = np.array([d, (d + 1) % 4, (d + 3) % 4])
        valid = set(self._valid_dirs(node))
        mask = np.array([o in valid for o in options])
        if not mask.any():  # dead end at a corner: bounce back
            self.dir_idx[i] = (d + 2) % 4
            return
        p = TURN_PROBS * mask
        self.dir_idx[i] = int(self.rng.choice(options, p=p / p.sum()))

    def step(self, n_steps: int = 1) -> None:
        """Advance all vehicles by ``n_steps * cfg.dt`` seconds, recording history."""
        cfg = self.cfg
        dt = float(cfg.dt)
        ar = np.arange(self.num_vehicles)
        for _ in range(int(n_steps)):
            noise = self.rng.normal(0.0, SPEED_SIGMA * math.sqrt(dt), size=self.num_vehicles)
            self.speed = np.clip(
                self.speed + SPEED_REVERSION * dt * (self.base_speed - self.speed) + noise,
                cfg.speed_min,
                cfg.speed_max,
            )
            remaining = self.speed * dt
            for _ in range(64):  # each pass moves every vehicle to its next intersection at most
                active = remaining > _EPS
                if not active.any():
                    break
                axis = self.dir_idx % 2
                sign = DIRECTIONS[self.dir_idx, axis]
                coord = self.pos[ar, axis] / self.block
                nxt = np.where(sign > 0, np.floor(coord + _EPS) + 1.0, np.ceil(coord - _EPS) - 1.0)
                dist = np.abs(nxt - coord) * self.block
                move = np.where(active, np.minimum(remaining, dist), 0.0)
                self.pos[ar, axis] += sign * move
                remaining = remaining - move
                for i in np.flatnonzero(active & (move >= dist - _EPS)):
                    self._turn(int(i))
            self.pos = np.clip(self.pos, 0.0, self.extent)
            self.time += dt
            self._history.append(self._state())

    # ------------------------------------------------------------- queries
    def positions(self) -> np.ndarray:
        """Current positions, shape ``(V, 2)`` in metres."""
        return self.pos.copy()

    def velocities(self) -> np.ndarray:
        """Current velocity vectors, shape ``(V, 2)`` in m/s."""
        return self.speed[:, None] * DIRECTIONS[self.dir_idx]

    def rsu_distances(self, pos: np.ndarray) -> np.ndarray:
        """Distances from ``pos`` (``(2,)`` or ``(N, 2)``) to every RSU."""
        pos = np.asarray(pos, dtype=float)
        return np.linalg.norm(pos[..., None, :] - self.rsu_pos, axis=-1)

    def nearest_rsu(self, pos: np.ndarray) -> tuple[int, float]:
        """Nearest RSU to ``pos``; returns ``(-1, dist)`` when it is beyond ``rsu_range``."""
        if len(self.rsu_pos) == 0:
            return -1, float("inf")
        d = self.rsu_distances(np.asarray(pos, dtype=float).reshape(2))
        j = int(d.argmin())
        dist = float(d[j])
        return (j if dist <= self.cfg.rsu_range else -1), dist

    def history(self, vid: int, k: int) -> np.ndarray:
        """Last ``k`` ``[x, y, vx, vy]`` records of vehicle ``vid`` (front-padded with the oldest)."""
        recs = self._history[-k:]
        out = np.stack([r[vid] for r in recs])
        if len(out) < k:
            out = np.concatenate([np.repeat(out[:1], k - len(out), axis=0), out])
        return out

    def trajectories(self) -> np.ndarray:
        """Full recorded history, shape ``(V, T, 4)``."""
        return np.stack(self._history, axis=1)
