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

from macropy.analysis.modelling.forecasting.arima import ARIMAForecast
from macropy.analysis.modelling.forecasting.bvar import BVARForecast
from macropy.analysis.modelling.forecasting.var import IRFResult, VARForecast
from macropy.analysis.modelling.forecasting.vecm import VECMForecast
from macropy.analysis.modelling.supervised.gmm import GMMPanel, GMMResult
from macropy.analysis.modelling.supervised.optimizer import (
    ModelOptimizer,
    OptimizationResult,
)
from macropy.analysis.modelling.supervised.panel_reg import PanelReg, PanelRegResult
from macropy.analysis.modelling.supervised.pipeline_backtest import (
    PipelineBacktest,
    PipelineBacktestResult,
)
from macropy.analysis.modelling.supervised.plsda import PLSDAModel
from macropy.analysis.modelling.supervised.pmg import PMGModel, PMGResult
from macropy.analysis.modelling.supervised.walk_forward_cv import (
    WalkForwardCV,
    WalkForwardResult,
)
from macropy.analysis.modelling.unsupervised.clustering import (
    HDBSCANRegimes,
    KMeansRegimes,
)
from macropy.analysis.modelling.unsupervised.pca import PCAModel
from macropy.analysis.modelling.unsupervised.pca_optimizer import PCAOptimizer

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
