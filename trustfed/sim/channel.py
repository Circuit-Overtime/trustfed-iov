"""Vehicle-to-infrastructure (V2I) wireless channel.

Large-scale fading follows the **log-distance path-loss model with log-normal
shadowing** (Rappaport, *Wireless Communications*, 2nd ed., Sec. 4.9):

.. math::

    PL(d)\\,[\\mathrm{dB}] = PL(d_0) + 10\\,n\\,\\log_{10}(d / d_0) + X_\\sigma,
    \\qquad X_\\sigma \\sim \\mathcal{N}(0, \\sigma^2)

with the free-space reference loss :math:`PL(d_0) = 20\\log_{10}(4\\pi d_0 f_c / c)`
at the 5.9 GHz DSRC / C-V2X carrier. The received SNR is
:math:`P_{tx} - PL(d) - N_0` (all in dB/dBm) and the achievable data rate is
the **Shannon capacity** :math:`R = B \\log_2(1 + \\mathrm{SNR})`, capped at
``max_rate_bps`` (default 27 Mbit/s, the top 802.11p / C-V2X PHY rate in a
10 MHz channel) since real radios use a finite set of modulation/coding schemes.

Packet errors are modelled with a logistic (sigmoid) curve of SNR, a common
smooth approximation of the PER-vs-SNR waterfall of a fixed modulation and
coding scheme. Beyond ``rsu_range`` the link is considered unusable (rate 0).
"""

from __future__ import annotations

import numpy as np

from trustfed.config import SimConfig

SPEED_OF_LIGHT = 3e8
CARRIER_HZ = 5.9e9  # IEEE 802.11p / C-V2X ITS band
REF_DIST_M = 1.0  # d0
SHADOWING_SIGMA_DB = 4.0  # typical urban V2I shadowing std
SNR_THRESHOLD_DB = -2.0  # SNR at which a packet is received with probability 0.5
SNR_SLOPE_DB = 1.5  # steepness of the PER waterfall


class ChannelModel:
    """Log-distance path loss + log-normal shadowing + Shannon rate.

    ``snr_db`` draws fresh shadowing by default (block fading per call);
    ``data_rate`` / ``packet_success_prob`` use the mean SNR unless an explicit
    ``snr`` (dB) is passed, so a caller can draw one shadowing realisation per
    transfer and evaluate rate and packet errors consistently.
    """

    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.pl0_db = 20.0 * np.log10(4.0 * np.pi * REF_DIST_M * CARRIER_HZ / SPEED_OF_LIGHT)

    def path_loss_db(self, dist) -> float | np.ndarray:
        """Mean path loss in dB at distance ``dist`` (m)."""
        d = np.maximum(np.asarray(dist, dtype=float), REF_DIST_M)
        out = self.pl0_db + 10.0 * self.cfg.path_loss_exp * np.log10(d / REF_DIST_M)
        return float(out) if out.ndim == 0 else out

    def snr_db(self, dist, shadowing: bool = True) -> float | np.ndarray:
        """Received SNR (dB) at ``dist``; adds log-normal shadowing when ``shadowing``."""
        d = np.asarray(dist, dtype=float)
        snr = self.cfg.tx_power_dbm - np.asarray(self.path_loss_db(d)) - self.cfg.noise_dbm
        if shadowing:
            snr = snr - self.rng.normal(0.0, SHADOWING_SIGMA_DB, size=d.shape)
        return float(snr) if np.ndim(snr) == 0 else snr

    def _snr(self, dist, snr):
        return np.asarray(self.snr_db(dist, shadowing=False) if snr is None else snr, dtype=float)

    def data_rate(self, dist, snr=None) -> float | np.ndarray:
        """Shannon capacity ``B log2(1 + SNR)`` in bit/s, capped at ``max_rate_bps``; 0 beyond ``rsu_range``."""
        d = np.asarray(dist, dtype=float)
        s = self._snr(d, snr)
        rate = self.cfg.bandwidth_hz * np.log2(1.0 + 10.0 ** (s / 10.0))
        if self.cfg.max_rate_bps and self.cfg.max_rate_bps > 0:
            rate = np.minimum(rate, self.cfg.max_rate_bps)
        rate = np.where(d <= self.cfg.rsu_range, rate, 0.0)
        return float(rate) if rate.ndim == 0 else rate

    def packet_success_prob(self, dist, snr=None) -> float | np.ndarray:
        """Per-packet delivery probability, ``sigmoid((SNR - th) / slope)``; 0 out of range."""
        d = np.asarray(dist, dtype=float)
        s = self._snr(d, snr)
        p = 1.0 / (1.0 + np.exp(-(s - SNR_THRESHOLD_DB) / SNR_SLOPE_DB))
        p = np.where(d <= self.cfg.rsu_range, p, 0.0)
        return float(p) if p.ndim == 0 else p
