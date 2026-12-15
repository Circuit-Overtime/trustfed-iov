"""Gradient-boosted tree baselines (XGBoost; Chen & Guestrin, KDD 2016).

* :class:`XGBoostBaseline` – centralised XGBoost on hand-crafted features.
* :func:`federated_xgb_bagging` – a simple federated ensemble: every client
  trains its own booster on local data and the server averages the
  per-client class probabilities (bagging / model averaging), weighted by
  local sample counts.  This is the "horizontal federated XGBoost without
  gradient sharing" baseline used for comparison with neural FL.

``xgboost`` is an optional dependency and is imported lazily.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _import_xgboost():
    try:
        import xgboost
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The XGBoost baseline needs the optional dependency 'xgboost'. "
            "Install it with `pip install xgboost` or `pip install trustfed-iov[xgboost]`."
        ) from exc
    return xgboost


def tabular_features(X: np.ndarray) -> np.ndarray:
    """Flattened window plus per-feature summary statistics.

    For ``X`` of shape ``(N, T, F)`` returns ``(N, T*F + 6*F)``: the raw window
    and per feature mean, std, min, max, last-minus-first and mean absolute
    first difference.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        return X
    diff = np.diff(X, axis=1) if X.shape[1] > 1 else np.zeros_like(X)
    stats = [
        X.mean(1),
        X.std(1),
        X.min(1),
        X.max(1),
        X[:, -1] - X[:, 0],
        np.abs(diff).mean(1),
    ]
    return np.concatenate([X.reshape(len(X), -1), *stats], axis=1).astype(np.float32)


class XGBoostBaseline:
    """XGBoost classifier on :func:`tabular_features`.

    Handles clients whose local data lacks some classes (labels are re-indexed
    internally and probabilities are expanded back to ``num_classes`` columns).
    """

    def __init__(
        self,
        num_classes: int = 4,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        seed: int = 0,
        **kw: Any,
    ):
        self.num_classes = num_classes
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=seed,
            tree_method="hist",
            n_jobs=2,
            **kw,
        )
        self._model = None
        self._classes: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> XGBoostBaseline:
        xgb = _import_xgboost()
        y = np.asarray(y, dtype=np.int64)
        self._classes = np.unique(y)
        if len(self._classes) < 2:
            self._model = None  # constant predictor
            return self
        remap = {c: i for i, c in enumerate(self._classes)}
        y_local = np.array([remap[v] for v in y])
        self._model = xgb.XGBClassifier(**self.params)
        self._model.fit(tabular_features(X), y_local)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("call fit() first")
        out = np.zeros((len(X), self.num_classes), dtype=np.float64)
        if self._model is None:
            out[:, self._classes[0]] = 1.0
            return out
        out[:, self._classes] = self._model.predict_proba(tabular_features(X))
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def federated_xgb_bagging(
    client_data: list[tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    num_classes: int = 4,
    **kw: Any,
) -> np.ndarray:
    """Federated bagging of per-client XGBoost models.

    Parameters
    ----------
    client_data : list of ``(X_i, y_i)`` local datasets.
    X_test : evaluation inputs.
    num_classes : number of classes.
    **kw : forwarded to :class:`XGBoostBaseline`.

    Returns
    -------
    (N_test,) predicted labels from the sample-weighted average of client probabilities.
    """
    proba = np.zeros((len(X_test), num_classes))
    total = 0
    for X, y in client_data:
        if len(y) == 0:
            continue
        model = XGBoostBaseline(num_classes=num_classes, **kw).fit(X, y)
        proba += len(y) * model.predict_proba(X_test)
        total += len(y)
    if total == 0:
        raise ValueError("no client data")
    return (proba / total).argmax(axis=1)
