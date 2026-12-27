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
    "plot_indicator_timeseries": "macropy.plots.economic.timeseries",
    "plot_group_comparison": "macropy.plots.economic.timeseries",
    "plot_heatmap_snapshot": "macropy.plots.economic.timeseries",
    "plot_regime_bands": "macropy.plots.economic.timeseries",
    # convergence
    "plot_sigma_convergence": "macropy.plots.models.convergence",
    "plot_beta_convergence": "macropy.plots.models.convergence",
    "plot_gap_analysis": "macropy.plots.models.convergence",
    # ml
    "plot_pca_biplot": "macropy.plots.models.ml",
    "plot_pca_scores": "macropy.plots.models.ml",
    "plot_pca_cv": "macropy.plots.models.ml",
    "plot_pca_summary": "macropy.plots.models.ml",
    "plot_plsda_scores": "macropy.plots.models.ml",
    "plot_plsda_vip": "macropy.plots.models.ml",
    "plot_plsda_cv": "macropy.plots.models.ml",
    "plot_plsda_summary": "macropy.plots.models.ml",
    # regression
    "plot_panelreg_coefs": "macropy.plots.models.regression",
    "plot_pmg_summary": "macropy.plots.models.regression",
    "plot_gmm_summary": "macropy.plots.models.regression",
    "plot_johansen_test": "macropy.plots.models.regression",
    "plot_coint_test": "macropy.plots.models.regression",
    "plot_vecm_forecast": "macropy.plots.models.regression",
    # forecasting
    "plot_arima_forecast": "macropy.plots.models.forecasting",
    "plot_var_forecast": "macropy.plots.models.forecasting",
    "plot_irf": "macropy.plots.models.forecasting",
    "plot_walk_forward_cv": "macropy.plots.models.forecasting",
    "plot_fan_chart": "macropy.plots.models.forecasting",
    # regime
    "plot_markov_probs": "macropy.plots.economic.regime",
    "plot_markov_ic": "macropy.plots.economic.regime",
    "plot_regime_summary": "macropy.plots.economic.regime",
    "plot_rankings_over_time": "macropy.plots.economic.regime",
    "plot_cycle_dating": "macropy.plots.economic.regime",
    "plot_concordance_heatmap": "macropy.plots.economic.regime",
    "plot_common_cycle": "macropy.plots.economic.regime",
    "plot_synchronisation_forecast": "macropy.plots.economic.regime",
    # vulnerability
    "plot_recession_probability": "macropy.plots.economic.vulnerability",
    "plot_debt_dynamics": "macropy.plots.economic.vulnerability",
    "plot_growth_at_risk": "macropy.plots.economic.vulnerability",
    # cross-country
    "plot_world_bank_comparison": "macropy.plots.economic.cross_country",
    # economic clock
    "plot_economic_clock": "macropy.plots.economic.economic_clock",
    # phase forecast / transition
    "plot_phase_forecast": "macropy.plots.economic.phase_forecast",
    "plot_phase_transition": "macropy.plots.economic.phase_transition",
    "plot_phase_duration": "macropy.plots.economic.phase_transition",
    # suggestion / FCI / predict-cycle
    "plot_yield_curve_signals": "macropy.plots.economic.suggestion",
    "plot_fci_heatmap": "macropy.plots.economic.suggestion",
    "plot_fci_timeseries": "macropy.plots.economic.suggestion",
    "plot_cycle_phase_heatmap": "macropy.plots.economic.suggestion",
    "plot_asset_class_tilts": "macropy.plots.economic.suggestion",
    "plot_sector_tilts_heatmap": "macropy.plots.economic.suggestion",
    "plot_sector_tilts_country": "macropy.plots.economic.suggestion",
    "plot_geographic_tilts": "macropy.plots.economic.suggestion",
    "plot_predict_cycle_heatmap": "macropy.plots.economic.suggestion",
    "plot_predict_cycle_probs": "macropy.plots.economic.suggestion",
    # leading indicator / backtest
    "plot_composite_leading_indicator": "macropy.plots.economic.leading_indicator",
    "plot_backtest_summary": "macropy.plots.models.backtest",
    # integrated outlook / common evaluation
    "plot_outlook_growth": "macropy.plots.economic.outlook",
    "plot_risk_dashboard": "macropy.plots.economic.outlook",
    "plot_forecast_metrics": "macropy.plots.models.evaluation",
    "plot_prediction_accuracy": "macropy.plots.models.evaluation",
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
