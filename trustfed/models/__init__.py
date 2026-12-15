"""Neural classifiers and tree-based baselines."""

from trustfed.models.nets import build_model
from trustfed.models.xgb import XGBoostBaseline, federated_xgb_bagging

__all__ = ["build_model", "XGBoostBaseline", "federated_xgb_bagging"]
