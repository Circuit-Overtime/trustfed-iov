"""Distribution of the training data over vehicles (FL clients).

* ``iid``       – uniform random split into (almost) equal shards.
* ``dirichlet`` – label-distribution skew: for every class ``k`` a vector
  ``p_k ~ Dir(alpha * 1_N)`` decides which share of that class each client
  receives (Hsu, Qi & Brown, "Measuring the effects of non-identical data
  distribution for federated visual classification", 2019).  Smaller
  ``alpha`` gives more heterogeneous (non-IID) clients.  Sampling is repeated
  until every client holds at least ``min_size`` samples, as in the reference
  implementation of Wang et al. (FedMA, ICLR 2020).
"""

from __future__ import annotations

import numpy as np


def partition(
    y: np.ndarray,
    num_clients: int,
    method: str,
    alpha: float,
    rng: np.random.Generator,
    min_size: int = 10,
) -> list[np.ndarray]:
    """Split sample indices ``0..len(y)-1`` among ``num_clients`` clients.

    Every index appears in exactly one returned array.

    Parameters
    ----------
    y : (N,) integer labels.
    num_clients : number of clients.
    method : ``"iid"`` or ``"dirichlet"``.
    alpha : Dirichlet concentration (ignored for ``iid``).
    rng : random generator.
    min_size : minimum samples per client (clamped to ``N // num_clients``).

    Returns
    -------
    list of sorted int64 index arrays, one per client.
    """
    y = np.asarray(y)
    n = len(y)
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    min_size = int(min(min_size, n // num_clients))
    method = method.lower()
    if method == "iid":
        parts = np.array_split(rng.permutation(n), num_clients)
    elif method == "dirichlet":
        parts = _dirichlet(y, num_clients, alpha, rng, min_size)
    else:
        raise ValueError(f"unknown partition method {method!r} (iid | dirichlet)")
    return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]


def _dirichlet(
    y: np.ndarray, num_clients: int, alpha: float, rng: np.random.Generator, min_size: int
) -> list[np.ndarray]:
    n = len(y)
    classes = np.unique(y)
    parts: list[list[int]] = [[] for _ in range(num_clients)]
    for _ in range(100):
        parts = [[] for _ in range(num_clients)]
        for k in classes:
            idx = rng.permutation(np.flatnonzero(y == k))
            p = rng.dirichlet(np.full(num_clients, alpha))
            # balance trick: clients that already hold >= N/num_clients get no more
            sizes = np.array([len(c) for c in parts])
            p = p * (sizes < n / num_clients)
            p = p / p.sum() if p.sum() > 0 else np.full(num_clients, 1.0 / num_clients)
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for c, chunk in enumerate(np.split(idx, cuts)):
                parts[c].extend(chunk.tolist())
        if min(len(c) for c in parts) >= min_size:
            break
    else:
        # fall back: move random samples from the largest clients to the small ones
        for c in range(num_clients):
            while len(parts[c]) < min_size:
                donor = int(np.argmax([len(q) for q in parts]))
                j = int(rng.integers(len(parts[donor])))
                parts[c].append(parts[donor].pop(j))
    return [np.array(c, dtype=np.int64) for c in parts]


def label_entropy(y: np.ndarray, num_classes: int) -> float:
    """Shannon entropy of the label histogram normalised by ``log(num_classes)``.

    Returns 1 for perfectly balanced labels, 0 for a single class (or no data).
    """
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0 or num_classes < 2:
        return 0.0
    p = np.bincount(y, minlength=num_classes)[:num_classes] / len(y)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(num_classes))


def data_quality(y: np.ndarray, num_classes: int, max_samples: int) -> float:
    """Data-quality score ``D_i`` of a client in ``[0, 1]``.

    ``D_i = 0.5 * min(n_i / max_samples, 1) + 0.5 * H_norm(y_i)``: clients with
    more samples and a more balanced (informative) label distribution score
    higher.  Used as the ``gamma`` term of the trust-weighted aggregation
    ``w_i = alpha*T_i + beta*E_i + gamma*D_i``.
    """
    n = len(y)
    size = min(n / max(max_samples, 1), 1.0)
    return float(0.5 * size + 0.5 * label_entropy(y, num_classes))
