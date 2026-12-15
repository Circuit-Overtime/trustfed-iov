"""Energy-awareness score used for client selection and aggregation weighting.

The score :math:`E_i \\in [0, 1]` combines residual battery, computing
capability, mobility stability and channel quality,

.. math::

    E_i = w_b\\, b_i + w_c \\min(1, f_i / f_{max}) + w_m\\, m_i
          + w_s\\, \\mathrm{clip}(\\mathrm{SNR}_i / \\mathrm{SNR}_{ref}, 0, 1),

following the resource-aware selection idea of FedCS (Nishio & Yonetani,
ICC 2019) and energy-aware vehicular FL (e.g. Xiao et al., IEEE TVT 2021):
vehicles with little battery, slow CPUs, short RSU dwell time or a bad
channel are likely to drain their battery or fail to upload in time.
"""

from __future__ import annotations

import numpy as np


def energy_score(
    battery,
    cpu_freq,
    mobility,
    snr_db,
    cpu_max: float = 3.0,
    snr_ref: float = 30.0,
    weights: tuple[float, float, float, float] = (0.4, 0.2, 0.2, 0.2),
) -> np.ndarray:
    """Energy / resource score in ``[0, 1]``.

    Parameters
    ----------
    battery:
        Residual battery fraction(s) in ``[0, 1]``.
    cpu_freq:
        CPU frequency in GHz; normalised by ``cpu_max``.
    mobility:
        Mobility stability in ``[0, 1]`` (e.g. predicted RSU dwell fraction).
    snr_db:
        Uplink SNR in dB; normalised by ``snr_ref`` (negative SNR -> 0).
    weights:
        ``(w_battery, w_cpu, w_mobility, w_channel)``; normalised to sum 1.

    Returns
    -------
    np.ndarray
        Broadcast array of scores (0-d inputs give a 1-element array).
    """
    b = np.clip(np.atleast_1d(np.asarray(battery, dtype=np.float64)), 0.0, 1.0)
    c = np.clip(np.atleast_1d(np.asarray(cpu_freq, dtype=np.float64)) / cpu_max, 0.0, 1.0)
    m = np.clip(np.atleast_1d(np.asarray(mobility, dtype=np.float64)), 0.0, 1.0)
    s = np.clip(np.atleast_1d(np.asarray(snr_db, dtype=np.float64)) / snr_ref, 0.0, 1.0)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (4,) or w.sum() <= 0 or (w < 0).any():
        raise ValueError("weights must be 4 non-negative numbers with positive sum")
    w = w / w.sum()
    return np.clip(w[0] * b + w[1] * c + w[2] * m + w[3] * s, 0.0, 1.0)


def eligible(battery, min_battery: float) -> np.ndarray:
    """Boolean mask of vehicles with enough battery to participate."""
    return np.atleast_1d(np.asarray(battery, dtype=np.float64)) >= min_battery
