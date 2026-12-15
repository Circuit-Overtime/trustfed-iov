"""Vehicle on-board-unit (OBU) energy model.

Each vehicle's OBU runs from a dedicated battery of ``battery_capacity_j``
joules, initialised at a random fraction in ``[battery_init_min,
battery_init_max]``. Energy is spent on

* **local training** – the **CMOS dynamic power model** (Burd & Brodersen,
  1996; used for FL by Tran et al., INFOCOM 2019): ``E = kappa * C * f^2``
  where ``C`` is the number of CPU cycles, ``f`` the clock frequency (Hz) and
  ``kappa`` the effective switched capacitance. ``C`` is proportional to the
  number of samples, epochs and model parameters;
* **radio transmission** – ``E = (P_tx / eta_PA + P_circuit) * airtime``;
* **baseline consumption** – sensing and beaconing keep the OBU busy at a
  per-vehicle idle power (``IDLE_POWER_MIN_W``–``IDLE_POWER_MAX_W``) while
  the simulation advances; V2V relaying is charged per packet by the network
  simulator.

Calibration (default config: 40 vehicles, 30 rounds of 10 s, 60 s mobility
warm-up, 20.9k-parameter MLP, ~240 samples per vehicle): one local epoch costs
roughly 3–100 J (median ~25 J, depending on ``f^2`` and the local data size)
and takes ~2–10 s, while idling costs 5–10 J per round. Training therefore
accounts for roughly 40–50 % of the fleet's energy, and a participant spends
several times more energy per round than an idle vehicle. With a 3 kJ battery
initialised uniformly in ``[5 %, 100 %]``, a vehicle drains about 10–25 % of
its capacity over the run, so the low-battery part of the fleet (about a
third) falls below ``min_battery`` and a few nearly-empty vehicles die before
round 30, which is what makes energy-aware selection matter.
"""

from __future__ import annotations

import numpy as np

from trustfed.config import SimConfig

KAPPA = 1e-27  # effective switched capacitance (J / (cycle * Hz^2))
#: Effective CPU cycles per model parameter per training sample (forward +
#: backward pass, memory traffic and framework overhead on an embedded CPU).
CYCLES_PER_PARAM = 2000.0
PA_EFFICIENCY = 0.35  # power-amplifier drain efficiency
CIRCUIT_POWER_W = 0.5  # RF chain power while transmitting
RX_ENERGY_FACTOR = 0.5  # receiving costs this fraction of transmitting
IDLE_POWER_MIN_W = 0.5  # baseline OBU power range (per vehicle): sensing + 10 Hz beaconing
IDLE_POWER_MAX_W = 1.0


def dbm_to_watt(dbm: float) -> float:
    return 10.0 ** ((dbm - 30.0) / 10.0)


class EnergyModel:
    """Battery bookkeeping plus CMOS / radio energy formulas for every vehicle."""

    def __init__(self, cfg: SimConfig, num_vehicles: int, rng: np.random.Generator):
        self.cfg = cfg
        self.num_vehicles = int(num_vehicles)
        self.capacity = float(cfg.battery_capacity_j)
        self.energy = self.capacity * rng.uniform(
            cfg.battery_init_min, cfg.battery_init_max, size=num_vehicles
        )
        self.cpu_freq = rng.uniform(cfg.cpu_freq_min_ghz, cfg.cpu_freq_max_ghz, size=num_vehicles)  # GHz
        self.idle_power = rng.uniform(IDLE_POWER_MIN_W, IDLE_POWER_MAX_W, size=num_vehicles)
        self.tx_power_w = dbm_to_watt(cfg.tx_power_dbm)
        #: seconds of local computation since the vehicle's last upload (set by train_energy)
        self.pending_compute_s = np.zeros(num_vehicles)
        self._consumed = 0.0

    # ------------------------------------------------------------ formulas
    def train_cycles(self, num_samples: int, epochs: int, model_params: int) -> float:
        return float(CYCLES_PER_PARAM * model_params * num_samples * epochs)

    def train_time(self, vid: int, num_samples: int, epochs: int, model_params: int) -> float:
        """Wall-clock seconds of local training, ``cycles / f``."""
        return self.train_cycles(num_samples, epochs, model_params) / (self.cpu_freq[vid] * 1e9)

    def train_energy(self, vid: int, num_samples: int, epochs: int, model_params: int) -> float:
        """Training energy in joules, ``kappa * cycles * f^2`` (does not consume).

        Also records the training duration in ``pending_compute_s[vid]`` so that the
        network simulator can account for the distance driven before the upload.
        """
        f_hz = self.cpu_freq[vid] * 1e9
        self.pending_compute_s[vid] = self.train_time(vid, num_samples, epochs, model_params)
        return float(KAPPA * self.train_cycles(num_samples, epochs, model_params) * f_hz**2)

    def tx_energy(self, vid: int, nbytes: int, data_rate: float) -> float:
        """Radio energy (J) to send ``nbytes`` at ``data_rate`` bit/s (does not consume)."""
        if data_rate <= 0:
            return 0.0
        airtime = nbytes * 8.0 / data_rate
        return float((self.tx_power_w / PA_EFFICIENCY + CIRCUIT_POWER_W) * airtime)

    # ---------------------------------------------------------- bookkeeping
    def consume(self, vid: int, joules: float) -> None:
        """Draw ``joules`` from vehicle ``vid``'s battery (clipped at empty)."""
        take = min(max(float(joules), 0.0), float(self.energy[vid]))
        self.energy[vid] -= take
        self._consumed += take

    def idle(self, seconds: float) -> None:
        """Baseline drain of every alive vehicle for ``seconds``."""
        take = np.minimum(self.idle_power * float(seconds), self.energy)
        self.energy -= take
        self._consumed += float(take.sum())

    def battery(self, vid: int) -> float:
        """Remaining charge of ``vid`` as a fraction in ``[0, 1]``."""
        return float(self.energy[vid] / self.capacity)

    def batteries(self) -> np.ndarray:
        return self.energy / self.capacity

    def alive(self) -> np.ndarray:
        return self.energy > 0.0

    def total_consumed(self) -> float:
        """Total joules drawn from all batteries since the start."""
        return float(self._consumed)
