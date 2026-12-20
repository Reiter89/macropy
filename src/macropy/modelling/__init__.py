"""Modelling subpackage — unsupervised and supervised models on the IMF feature matrix.

Public API
----------
Unsupervised
  - ``PCAModel``         — PCA with explained variance, loadings, biplots
  - ``PCAOptimizer``     — Cross-validated component selection (PRESS Q²)
  - ``KMeansRegimes``    — K-Means data-driven regime clustering
  - ``HDBSCANRegimes``   — HDBSCAN density-based regime clustering
Supervised
  - ``PLSDAModel``       — PLS-DA with VIP scores, coefficients, cross-val accuracy
  - ``PanelReg``         — Fixed/random-effects panel regression (requires statsmodels)
  - ``PMGModel``         — Pooled Mean Group / Mean Group panel estimator (PSS 1999)
  - ``PMGResult``        — PMG/MG result container with Hausman test
  - ``ModelOptimizer``   — Hyperparameter search via sklearn Pipeline (leakage-safe)
  - ``OptimizationResult``— Result container for ModelOptimizer
  - ``WalkForwardCV``    — Time-series-safe walk-forward cross-validation
  - ``WalkForwardResult``— Result container for WalkForwardCV
Forecasting
  - ``ARIMAForecast``    — Per-country ARIMA projection with optional auto order selection
  - ``VARForecast``      — Per-country VAR(p) with impulse response functions
  - ``IRFResult``        — Impulse response result wrapper
  - ``VECMForecast``     — Per-country VECM with Johansen cointegration test
  - ``BVARForecast``     — Bayesian VAR with Minnesota prior and fan charts
"""

from macropy.modelling.forecasting.arima import ARIMAForecast
from macropy.modelling.forecasting.bvar import BVARForecast
from macropy.modelling.forecasting.var import IRFResult, VARForecast
from macropy.modelling.forecasting.vecm import VECMForecast
from macropy.modelling.supervised.gmm import GMMPanel, GMMResult
from macropy.modelling.supervised.optimizer import ModelOptimizer, OptimizationResult
from macropy.modelling.supervised.panel_reg import PanelReg, PanelRegResult
from macropy.modelling.supervised.pipeline_backtest import (
    PipelineBacktest,
    PipelineBacktestResult,
)
from macropy.modelling.supervised.plsda import PLSDAModel
from macropy.modelling.supervised.pmg import PMGModel, PMGResult
from macropy.modelling.supervised.walk_forward_cv import (
    WalkForwardCV,
    WalkForwardResult,
)
from macropy.modelling.unsupervised.clustering import HDBSCANRegimes, KMeansRegimes
from macropy.modelling.unsupervised.pca import PCAModel
from macropy.modelling.unsupervised.pca_optimizer import PCAOptimizer

__all__ = [
    "PCAModel",
    "PCAOptimizer",
    "KMeansRegimes",
    "HDBSCANRegimes",
    "PLSDAModel",
    "PanelReg",
    "PanelRegResult",
    "PMGModel",
    "PMGResult",
    "GMMPanel",
    "GMMResult",
    "ModelOptimizer",
    "OptimizationResult",
    "WalkForwardCV",
    "WalkForwardResult",
    "PipelineBacktest",
    "PipelineBacktestResult",
    "ARIMAForecast",
    "VARForecast",
    "IRFResult",
    "VECMForecast",
    "BVARForecast",
]
