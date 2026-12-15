"""Synthetic Internet-of-Vehicles driving-behaviour dataset.

Each sample is a short multivariate time series of ``T`` CAN-bus / ADAS
measurements (``F = 8`` features) recorded on board a vehicle, labelled with
one of four driving behaviours that are relevant to road safety:

* ``normal``      – smooth longitudinal and lateral control, comfortable headway;
* ``aggressive``  – large accelerations and jerk, hard braking, short headway,
  high engine speed;
* ``drowsy``      – slow lane drift with delayed, low-frequency steering
  corrections and a gradual decay of speed;
* ``distracted``  – long periods without steering input interrupted by sudden
  corrective steering spikes, irregular braking and lane-offset jumps.

The signals are generated from simple physical processes (AR(1) accelerations,
kinematic integration of speed, a lane-keeping loop driven by the steering
angle, a gear-dependent engine model, car-following headway).  Every sample
draws its own *driver style*: the behaviour parameters of the true class are
blended with those of a random other class, so classes overlap and the task
is learnable but not trivial.  Additive sensor noise is controlled by
``DataConfig.noise_level``.  Generation is fully deterministic given ``seed``.

Features are standardised with statistics computed on the training split only.
"""

from __future__ import annotations

import numpy as np

from trustfed.config import DataConfig

FEATURE_NAMES: list[str] = [
    "speed",
    "accel",
    "brake",
    "steering",
    "jerk",
    "rpm",
    "lane_offset",
    "headway",
]
CLASS_NAMES: list[str] = ["normal", "aggressive", "drowsy", "distracted"]

# Behaviour parameters per class (rows follow CLASS_NAMES).
_PARAM_NAMES = [
    "v0",  # initial speed (m/s)
    "acc_sigma",  # std of acceleration innovations (m/s^2)
    "acc_phi",  # AR(1) smoothness of acceleration
    "acc_drift",  # constant acceleration bias (m/s^2), drowsy speed decay
    "brake_rate",  # probability of a braking event per step
    "brake_mag",  # deceleration of a braking event (m/s^2)
    "steer_sigma",  # std of smooth steering innovations (deg)
    "steer_spike_rate",  # probability of a corrective steering spike per step
    "steer_spike_mag",  # magnitude of a steering spike (deg)
    "lane_drift",  # std of the lane-offset random walk (m)
    "lane_gain",  # strength / promptness of lane-keeping correction
    "headway",  # mean time headway (s)
    "rpm_gain",  # engine speed gain (sporty gear selection)
]
_CLASS_PARAMS = np.array(
    [
        # v0  aσ   aφ   drift brR  brM  stσ  spR   spM  lane  gain  hw   rpm
        [22.0, 0.35, 0.85, 0.00, 0.04, 1.5, 0.6, 0.02, 3.0, 0.03, 0.60, 2.4, 1.00],  # normal
        [26.0, 1.30, 0.55, 0.15, 0.18, 4.0, 1.4, 0.06, 5.0, 0.05, 0.70, 1.0, 1.35],  # aggressive
        [20.0, 0.25, 0.93, -0.30, 0.02, 1.2, 0.3, 0.02, 2.0, 0.14, 0.12, 2.8, 0.90],  # drowsy
        [21.0, 0.50, 0.75, -0.05, 0.14, 3.0, 0.2, 0.22, 9.0, 0.09, 0.35, 1.9, 1.00],  # distracted
    ],
    dtype=np.float64,
)
# Maximum fraction a driver style borrows from another class and log-normal
# jitter of individual parameters (control the class overlap).
_STYLE_MIX = 0.35
_STYLE_JITTER = 0.08
# Typical magnitude of every feature, used to scale sensor noise.
_FEATURE_SCALE = np.array([4.0, 0.8, 0.25, 2.5, 0.8, 400.0, 0.3, 0.6])


def _simulate(params: np.ndarray, seq_len: int, rng: np.random.Generator) -> np.ndarray:
    """Integrate the driving processes for a batch of per-sample parameters.

    Parameters
    ----------
    params : (N, P) behaviour parameters, columns as in ``_PARAM_NAMES``.
    seq_len : number of time steps ``T`` (1 step = 0.5 s).
    rng : random generator.

    Returns
    -------
    (N, T, 8) array of raw (unscaled) features.
    """
    n = params.shape[0]
    p = {name: params[:, i] for i, name in enumerate(_PARAM_NAMES)}
    dt = 0.5
    warm = 8  # burn-in steps so the AR processes start near stationarity
    steps = seq_len + warm

    accel = np.zeros((n, steps))
    brake = np.zeros((n, steps))
    steer = np.zeros((n, steps))
    lane = np.zeros((n, steps))
    a_prev = rng.normal(0.0, 1.0, n) * p["acc_sigma"]
    s_prev = np.zeros(n)
    l_prev = rng.normal(0.0, 0.15, n)
    lag = 3  # drowsy drivers react to the lane offset with a delay
    for t in range(steps):
        # longitudinal: AR(1) acceleration + drift + braking events
        a = p["acc_phi"] * a_prev + p["acc_sigma"] * rng.normal(size=n) + p["acc_drift"] * (1 - p["acc_phi"])
        brake_evt = rng.random(n) < p["brake_rate"]
        b = np.where(brake_evt, np.clip(p["brake_mag"] * rng.uniform(0.5, 1.2, n), 0, None), 0.0)
        a = a - b
        accel[:, t] = a
        brake[:, t] = np.clip(b / 6.0 + np.clip(-a, 0, None) * 0.05, 0.0, 1.0)
        a_prev = a + b * 0.7  # brake impulse mostly released next step

        # lateral: steering = smooth noise + lane keeping (possibly delayed) + spikes
        ref = lane[:, t - lag] if t >= lag else l_prev
        keep = -p["lane_gain"] * 6.0 * ref
        spike_evt = rng.random(n) < p["steer_spike_rate"]
        spike = np.where(
            spike_evt, -np.sign(ref + 1e-9) * p["steer_spike_mag"] * rng.uniform(0.6, 1.3, n), 0.0
        )
        s = 0.6 * s_prev + p["steer_sigma"] * rng.normal(size=n) + 0.4 * keep + spike
        steer[:, t] = s
        s_prev = s * (1 - spike_evt * 0.8)
        l_new = l_prev + 0.02 * s + p["lane_drift"] * rng.normal(size=n)
        lane[:, t] = l_new
        l_prev = l_new

    accel, brake, steer, lane = (arr[:, warm:] for arr in (accel, brake, steer, lane))
    speed = np.clip(p["v0"][:, None] + np.cumsum(accel, axis=1) * dt, 0.0, 45.0)
    jerk = np.diff(accel, axis=1, prepend=accel[:, :1]) / dt
    gear = np.clip(np.ceil(speed / 7.0), 1, 6)
    rpm = 800.0 + p["rpm_gain"][:, None] * (speed / gear) * 190.0 + 120.0 * np.clip(accel, 0, None)
    hw_noise = np.cumsum(rng.normal(0.0, 0.08, (n, seq_len)), axis=1)
    headway = np.clip(p["headway"][:, None] - 0.08 * accel + hw_noise, 0.3, 6.0)
    return np.stack([speed, accel, brake, steer, jerk, rpm, lane, headway], axis=-1)


def generate_raw(
    num_samples: int, seq_len: int, noise_level: float, rng: np.random.Generator, num_classes: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unstandardised samples with (approximately) balanced classes.

    Returns
    -------
    X : (N, T, F) float32, y : (N,) int64
    """
    if not 2 <= num_classes <= len(CLASS_NAMES):
        raise ValueError(f"num_classes must be in [2, {len(CLASS_NAMES)}]")
    y = np.arange(num_samples) % num_classes
    rng.shuffle(y)
    base = _CLASS_PARAMS[y]
    # driver style: blend towards a random other class (overlap between classes)
    other = (y + rng.integers(1, num_classes, num_samples)) % num_classes
    mix = rng.beta(1.0, 4.0, num_samples)[:, None] * _STYLE_MIX
    params = (1 - mix) * base + mix * _CLASS_PARAMS[other]
    # individual variation of every parameter (vehicle type, road, traffic)
    params = params * np.exp(rng.normal(0.0, _STYLE_JITTER, params.shape))
    params[:, 3] = params[:, 3] + rng.normal(0.0, 0.05, num_samples)  # drift can change sign
    X = _simulate(params, seq_len, rng)
    X = X + noise_level * _FEATURE_SCALE * rng.normal(size=X.shape)
    return X.astype(np.float32), y.astype(np.int64)


def make_iov_dataset(cfg: DataConfig, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the train/test split of the synthetic IoV behaviour dataset.

    Parameters
    ----------
    cfg : DataConfig
        ``num_samples`` (train + test), ``seq_len``, ``num_classes``,
        ``test_frac`` and ``noise_level`` are used.
    seed : int
        Seed of the generator; the same seed always gives identical arrays.

    Returns
    -------
    X_train, y_train, X_test, y_test
        ``X_*`` have shape ``(N, T, F)`` (float32), standardised per feature
        with the mean / std of the training split; ``y_*`` are int64 labels.
    """
    rng = np.random.default_rng(seed)
    X, y = generate_raw(cfg.num_samples, cfg.seq_len, cfg.noise_level, rng, cfg.num_classes)
    n_test = int(round(cfg.num_samples * cfg.test_frac))
    # stratified split so both parts stay class balanced
    test_idx = []
    for c in range(cfg.num_classes):
        idx = np.flatnonzero(y == c)
        k = int(round(len(idx) * n_test / max(cfg.num_samples, 1)))
        test_idx.append(rng.choice(idx, k, replace=False))
    test_mask = np.zeros(cfg.num_samples, dtype=bool)
    test_mask[np.concatenate(test_idx)] = True
    X_tr, y_tr, X_te, y_te = X[~test_mask], y[~test_mask], X[test_mask], y[test_mask]
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr = ((X_tr - mean) / std).astype(np.float32)
    X_te = ((X_te - mean) / std).astype(np.float32)
    return X_tr, y_tr, X_te, y_te
