"""macropy.plots - economic plot helpers.

The public plotting functions are exported as lightweight wrappers so
``from macropy.plots import *`` works without importing every
plotting backend immediately.  The concrete plotting module is imported when
the function is called.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable

_EXPORTS: dict[str, str] = {
    # timeseries
    "plot_indicator_timeseries": "macropy.plots.timeseries",
    "plot_group_comparison": "macropy.plots.timeseries",
    "plot_heatmap_snapshot": "macropy.plots.timeseries",
    "plot_regime_bands": "macropy.plots.timeseries",
    # convergence
    "plot_sigma_convergence": "macropy.plots.convergence",
    "plot_beta_convergence": "macropy.plots.convergence",
    "plot_gap_analysis": "macropy.plots.convergence",
    # ml
    "plot_pca_biplot": "macropy.plots.ml",
    "plot_pca_scores": "macropy.plots.ml",
    "plot_pca_cv": "macropy.plots.ml",
    "plot_pca_summary": "macropy.plots.ml",
    "plot_plsda_scores": "macropy.plots.ml",
    "plot_plsda_vip": "macropy.plots.ml",
    "plot_plsda_cv": "macropy.plots.ml",
    "plot_plsda_summary": "macropy.plots.ml",
    # regression
    "plot_panelreg_coefs": "macropy.plots.regression",
    "plot_pmg_summary": "macropy.plots.regression",
    "plot_gmm_summary": "macropy.plots.regression",
    "plot_johansen_test": "macropy.plots.regression",
    "plot_coint_test": "macropy.plots.regression",
    "plot_vecm_forecast": "macropy.plots.regression",
    # forecasting
    "plot_arima_forecast": "macropy.plots.forecasting",
    "plot_var_forecast": "macropy.plots.forecasting",
    "plot_irf": "macropy.plots.forecasting",
    "plot_walk_forward_cv": "macropy.plots.forecasting",
    "plot_fan_chart": "macropy.plots.forecasting",
    # regime
    "plot_markov_probs": "macropy.plots.regime",
    "plot_markov_ic": "macropy.plots.regime",
    "plot_regime_summary": "macropy.plots.regime",
    "plot_rankings_over_time": "macropy.plots.regime",
    "plot_cycle_dating": "macropy.plots.regime",
    "plot_concordance_heatmap": "macropy.plots.regime",
    "plot_common_cycle": "macropy.plots.regime",
    "plot_synchronisation_forecast": "macropy.plots.regime",
    # vulnerability
    "plot_recession_probability": "macropy.plots.vulnerability",
    "plot_debt_dynamics": "macropy.plots.vulnerability",
    "plot_growth_at_risk": "macropy.plots.vulnerability",
    # cross-country
    "plot_world_bank_comparison": "macropy.plots.cross_country",
    # economic clock
    "plot_economic_clock": "macropy.plots.economic_clock",
    # phase forecast / transition
    "plot_phase_forecast": "macropy.plots.phase_forecast",
    "plot_phase_transition": "macropy.plots.phase_transition",
    "plot_phase_duration": "macropy.plots.phase_transition",
    # suggestion / FCI / predict-cycle
    "plot_yield_curve_signals": "macropy.plots.suggestion",
    "plot_fci_heatmap": "macropy.plots.suggestion",
    "plot_fci_timeseries": "macropy.plots.suggestion",
    "plot_cycle_phase_heatmap": "macropy.plots.suggestion",
    "plot_asset_class_tilts": "macropy.plots.suggestion",
    "plot_sector_tilts_heatmap": "macropy.plots.suggestion",
    "plot_sector_tilts_country": "macropy.plots.suggestion",
    "plot_geographic_tilts": "macropy.plots.suggestion",
    "plot_predict_cycle_heatmap": "macropy.plots.suggestion",
    "plot_predict_cycle_probs": "macropy.plots.suggestion",
    # leading indicator / backtest
    "plot_composite_leading_indicator": "macropy.plots.leading_indicator",
    "plot_backtest_summary": "macropy.plots.backtest",
    # integrated outlook / common evaluation
    "plot_outlook_growth": "macropy.plots.outlook",
    "plot_risk_dashboard": "macropy.plots.outlook",
    "plot_forecast_metrics": "macropy.plots.evaluation",
    "plot_prediction_accuracy": "macropy.plots.evaluation",
}

__all__ = list(_EXPORTS)


def _resolve(name: str) -> Callable[..., Any]:
    module = import_module(_EXPORTS[name])
    return getattr(module, name)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _resolve(name)
    globals()[name] = value
    return value
