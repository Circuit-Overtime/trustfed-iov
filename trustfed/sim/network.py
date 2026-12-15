"""Packet-level vehicular network simulator (V2I uploads + V2V relaying).

The simulator ties together :class:`~trustfed.sim.mobility.MobilityModel`,
:class:`~trustfed.sim.channel.ChannelModel` and
:class:`~trustfed.sim.energy.EnergyModel`:

* **V2I transfers** (:meth:`NetworkSimulator.transmit`) split a model into
  ``packet_size_bytes`` packets. One shadowing realisation is drawn per
  transfer (block fading); each packet is retried up to ``MAX_TX_ATTEMPTS``
  times (stop-and-wait ARQ) with i.i.d. success probability from the channel
  model, so the number of attempts per packet is geometric. The transfer
  fails if any packet exhausts its retries, if the vehicle is (or drives) out
  of its RSU's coverage before the last packet is delivered, or if its battery
  runs out. Latency = airtime + MAC overhead + RSU-to-edge backhaul delay.
* **V2V relaying** (:meth:`NetworkSimulator.advance`): every step each alive
  vehicle with a neighbour within ``V2V_RANGE_M`` is asked to relay a Poisson
  number of packets. Honest vehicles forward a packet with probability
  ``HONEST_FORWARD_P`` (residual V2V losses); selfish / malicious vehicles
  (:meth:`set_misbehaving`) only with their ``forwarding_ratio``.
* **Behaviour history** for the trust module: forwarding ratio and transfer
  reliability are kept as exponentially-decayed **beta reputations** (Jøsang &
  Ismail, 2002): ``(s + 1) / (n + 2)`` with decayed success / total counts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from trustfed.config import SimConfig
from trustfed.sim.channel import ChannelModel
from trustfed.sim.energy import RX_ENERGY_FACTOR, EnergyModel
from trustfed.sim.mobility import MobilityModel
from trustfed.types import TxResult, VehicleState

MAX_TX_ATTEMPTS = 4  # 1 transmission + 3 retransmissions per packet
MAC_OVERHEAD_S = 1e-4  # per transmission attempt (DIFS + backoff + ACK)
BACKHAUL_DELAY_S = 0.02  # RSU <-> edge server wired backhaul (one way)
V2V_RANGE_M = 300.0
RELAY_RATE_PPS = 4.0  # relay requests per second per vehicle with neighbours
HONEST_FORWARD_P = 0.95
RELAY_ENERGY_J = 2e-3  # energy to receive + forward one packet over V2V
FORWARD_DECAY = 0.97  # per-step decay of forwarding counts
RELIABILITY_DECAY = 0.9  # per-transfer decay of reliability counts


class NetworkSimulator:
    """Vehicular network: mobility + channel + energy + packet-level transfers."""

    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        self.cfg = cfg
        seeds = rng.integers(0, 2**63 - 1, size=4)
        self.mobility = MobilityModel(cfg, np.random.default_rng(seeds[0]))
        self.channel = ChannelModel(cfg, np.random.default_rng(seeds[1]))
        self.energy = EnergyModel(cfg, cfg.num_vehicles, np.random.default_rng(seeds[2]))
        self.rng = np.random.default_rng(seeds[3])
        self.num_vehicles = int(cfg.num_vehicles)
        self.num_rsus = len(self.mobility.rsu_pos)
        self.num_edges = int(self.mobility.rsu_to_edge.max()) + 1 if self.num_rsus else 0

        v = self.num_vehicles
        self.misbehaving = np.zeros(v, dtype=bool)
        self.forward_p = np.full(v, HONEST_FORWARD_P)
        self._fwd_asked = np.zeros(v)
        self._fwd_done = np.zeros(v)
        self._rel_ok = np.zeros(v)
        self._rel_n = np.zeros(v)
        # lifetime counters
        self.total_relay_asked = np.zeros(v, dtype=np.int64)
        self.total_relay_done = np.zeros(v, dtype=np.int64)
        self.reset_round_stats()

    # ------------------------------------------------------------ behaviour
    def set_misbehaving(self, vids: Iterable[int], forwarding_ratio: float) -> None:
        """Mark ``vids`` as selfish relays that forward only ``forwarding_ratio`` of packets."""
        for vid in vids:
            self.misbehaving[int(vid)] = True
            self.forward_p[int(vid)] = float(np.clip(forwarding_ratio, 0.0, 1.0))

    def _relay_step(self) -> None:
        pos = self.mobility.pos
        alive = self.energy.alive()
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        has_nb = (d <= V2V_RANGE_M).any(1) & alive
        asked = self.rng.poisson(RELAY_RATE_PPS * self.cfg.dt, size=self.num_vehicles) * has_nb
        done = self.rng.binomial(asked, self.forward_p)
        self._fwd_asked = FORWARD_DECAY * self._fwd_asked + asked
        self._fwd_done = FORWARD_DECAY * self._fwd_done + done
        self.total_relay_asked += asked
        self.total_relay_done += done
        self._r["relay_asked"] += int(asked.sum())
        self._r["relay_done"] += int(done.sum())
        for vid in np.flatnonzero(done):
            self.energy.consume(int(vid), RELAY_ENERGY_J * done[vid])

    def advance(self, seconds: float) -> None:
        """Move the simulation forward by ``seconds`` (rounded to whole ``dt`` steps)."""
        n = max(1, int(round(seconds / self.cfg.dt)))
        for _ in range(n):
            self._r["sim_time"] += self.cfg.dt
            self.mobility.step(1)
            self.energy.idle(self.cfg.dt)
            self._relay_step()

    def forwarding_ratio(self, vid: int) -> float:
        """Smoothed fraction of relay requests that ``vid`` actually forwarded."""
        return float((self._fwd_done[vid] + 1.0) / (self._fwd_asked[vid] + 2.0))

    def reliability(self, vid: int) -> float:
        """Smoothed fraction of ``vid``'s V2I transfers that succeeded."""
        return float((self._rel_ok[vid] + 1.0) / (self._rel_n[vid] + 2.0))

    # ---------------------------------------------------------------- state
    def _link(self, pos: np.ndarray) -> tuple[int, float]:
        return self.mobility.nearest_rsu(pos)

    def vehicle_states(self) -> list[VehicleState]:
        """Snapshot of every vehicle (mean-SNR link quality to its nearest RSU)."""
        pos = self.mobility.positions()
        vel = self.mobility.velocities()
        alive = self.energy.alive()
        out = []
        for vid in range(self.num_vehicles):
            rsu, dist = self._link(pos[vid])
            snr = float(self.channel.snr_db(dist, shadowing=False)) if math.isfinite(dist) else -np.inf
            rate = float(self.channel.data_rate(dist)) if rsu >= 0 else 0.0
            out.append(
                VehicleState(
                    vid=vid,
                    pos=pos[vid].copy(),
                    vel=vel[vid].copy(),
                    rsu_id=rsu,
                    edge_id=int(self.mobility.rsu_to_edge[rsu]) if rsu >= 0 else -1,
                    battery=self.energy.battery(vid),
                    cpu_freq=float(self.energy.cpu_freq[vid]),
                    snr_db=snr,
                    data_rate=rate,
                    alive=bool(alive[vid]),
                )
            )
        return out

    # ------------------------------------------------------------- transfers
    def _record(self, vid: int, ok: bool) -> None:
        self._rel_ok[vid] = RELIABILITY_DECAY * self._rel_ok[vid] + float(ok)
        self._rel_n[vid] = RELIABILITY_DECAY * self._rel_n[vid] + 1.0
        self._r["transfers"] += 1
        self._r["failures"] += int(not ok)

    def transmit(
        self, vid: int, nbytes: int, direction: str = "up", delay_s: float | None = None
    ) -> TxResult:
        """Packetised transfer of ``nbytes`` between vehicle ``vid`` and its RSU.

        Parameters
        ----------
        direction:
            ``"up"`` (vehicle -> RSU, charges transmit energy) or ``"down"``
            (RSU -> vehicle, charges receive energy).
        delay_s:
            Seconds between "now" and the start of the transfer (e.g. local
            training time). Defaults to ``energy.pending_compute_s[vid]`` for
            uploads (consumed by this call) and 0 for downloads. The vehicle
            position is extrapolated at constant velocity over this delay.
        """
        if direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")
        cfg = self.cfg
        nbytes = int(nbytes)
        n_pkts = max(1, math.ceil(nbytes / cfg.packet_size_bytes))
        if delay_s is None:
            delay_s = float(self.energy.pending_compute_s[vid]) if direction == "up" else 0.0
        if direction == "up":
            self.energy.pending_compute_s[vid] = 0.0

        def fail(latency=0.0, energy=0.0, sent=0, delivered=0) -> TxResult:
            self._record(vid, False)
            self._r["pkts_offered"] += n_pkts
            self._r["pkts_delivered"] += delivered
            self._r["attempts"] += sent
            self._r["bytes_on_air"] += sent * cfg.packet_size_bytes
            return TxResult(False, latency, energy, sent, delivered, nbytes)

        if not self.energy.alive()[vid]:
            return fail()
        vel = self.mobility.velocities()[vid]
        pos0 = self.mobility.pos[vid] + vel * delay_s
        rsu, dist = self._link(pos0)
        if rsu < 0:
            return fail()

        snr = self.channel.snr_db(dist, shadowing=True)
        rate = float(self.channel.data_rate(dist, snr=snr))
        p = float(self.channel.packet_success_prob(dist, snr=snr))
        if rate <= 0 or p <= 0:
            return fail()
        tries = self.rng.geometric(p, size=n_pkts) if p < 1 else np.ones(n_pkts, dtype=np.int64)
        attempts = np.minimum(tries, MAX_TX_ATTEMPTS)
        pkt_air = cfg.packet_size_bytes * 8.0 / rate
        cum = np.cumsum(attempts)  # attempts used up to and including packet i
        # Packet i is delivered iff it succeeds within its retry budget, its last
        # attempt ends while the vehicle is still inside the RSU's coverage and the
        # battery can still pay for that attempt. Stop-and-wait ARQ: the transfer
        # stops at the first packet that is not delivered.
        t_done = cum * (pkt_air + MAC_OVERHEAD_S)
        pos_done = pos0[None, :] + vel[None, :] * t_done[:, None]
        covered = np.linalg.norm(pos_done - self.mobility.rsu_pos[rsu], axis=1) <= cfg.rsu_range
        e_attempt = self.energy.tx_energy(vid, cfg.packet_size_bytes, rate)
        if direction == "down":
            e_attempt *= RX_ENERGY_FACTOR
        budget = float(self.energy.energy[vid])
        affordable = int(budget // e_attempt) if e_attempt > 0 else np.iinfo(np.int64).max
        good = (tries <= MAX_TX_ATTEMPTS) & covered & (cum <= affordable)
        first_bad = int(np.argmin(good)) if not good.all() else n_pkts
        delivered = first_bad
        # attempts spent: everything up to and including the failing packet (its
        # retries go on air even if the vehicle has just left coverage), but never
        # more than the battery can pay for
        sent = int(min(cum[min(first_bad, n_pkts - 1)], affordable))
        airtime = sent * pkt_air
        latency = airtime + sent * MAC_OVERHEAD_S + BACKHAUL_DELAY_S
        e = min(sent * e_attempt, budget)
        self.energy.consume(vid, e)
        self._r["airtime"] += airtime
        if first_bad < n_pkts:
            return fail(latency, e, sent, delivered)

        self._record(vid, True)
        self._r["pkts_offered"] += n_pkts
        self._r["pkts_delivered"] += n_pkts
        self._r["attempts"] += sent
        self._r["bytes_on_air"] += sent * cfg.packet_size_bytes
        self._r["latency_sum"] += latency
        self._r["bytes_" + direction] += nbytes
        self._r["bits_ok"] += nbytes * 8.0
        return TxResult(True, latency, e, sent, n_pkts, nbytes)

    # ----------------------------------------------------------------- stats
    def reset_round_stats(self) -> None:
        """Zero the per-round counters reported by :meth:`stats`."""
        self._r = {
            "transfers": 0,
            "failures": 0,
            "pkts_offered": 0,
            "pkts_delivered": 0,
            "attempts": 0,
            "latency_sum": 0.0,
            "airtime": 0.0,
            "bits_ok": 0.0,
            "bytes_up": 0,
            "bytes_down": 0,
            "relay_asked": 0,
            "relay_done": 0,
            "bytes_on_air": 0,
            "sim_time": 0.0,
        }
        self._energy_mark = self.energy.total_consumed()

    def stats(self) -> dict:
        """Per-round network metrics since the last :meth:`reset_round_stats`.

        * ``pdr`` counts V2I model packets and V2V relayed packets together;
          ``v2i_pdr`` / ``v2v_pdr`` split them. Failed V2I transfers count the
          packets actually delivered before the failure.
        * ``throughput_bps`` is the V2I **goodput**: bits of successfully
          completed model transfers (up + down) divided by the simulated time
          elapsed since the reset (``sim_time_s``, i.e. the round duration;
          falls back to ``round_duration`` if the clock was not advanced).
        * ``phy_rate_bps`` is the airtime-weighted mean PHY rate of all V2I
          transmissions (bits on air / airtime, capped by ``max_rate_bps``).
        * ``bytes_on_air`` counts every V2I transmission attempt, including
          retransmissions and attempts of failed transfers.
        * ``avg_latency_s`` averages successful transfers only.
        * ``energy_j`` is all battery energy drawn this round (idle, relaying,
          radio and any training charged via ``energy.consume``).
        """
        r = self._r
        ok = r["transfers"] - r["failures"]
        offered = r["pkts_offered"] + r["relay_asked"]
        duration = r["sim_time"] if r["sim_time"] > 0 else float(self.cfg.round_duration)
        return {
            "pdr": (r["pkts_delivered"] + r["relay_done"]) / offered if offered else 1.0,
            "v2i_pdr": r["pkts_delivered"] / r["pkts_offered"] if r["pkts_offered"] else 1.0,
            "v2v_pdr": r["relay_done"] / r["relay_asked"] if r["relay_asked"] else 1.0,
            "avg_latency_s": r["latency_sum"] / ok if ok else 0.0,
            "throughput_bps": r["bits_ok"] / duration if duration > 0 else 0.0,
            "phy_rate_bps": r["bytes_on_air"] * 8.0 / r["airtime"] if r["airtime"] > 0 else 0.0,
            "bytes_up": int(r["bytes_up"]),
            "bytes_down": int(r["bytes_down"]),
            "bytes_on_air": int(r["bytes_on_air"]),
            "sim_time_s": float(r["sim_time"]),
            "energy_j": self.energy.total_consumed() - self._energy_mark,
            "alive": int(self.energy.alive().sum()),
            "transfers": int(r["transfers"]),
            "failed_transfers": int(r["failures"]),
        }
