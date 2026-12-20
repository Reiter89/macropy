"""Smoke tests for integrated outlook and forecast-evaluation plots."""

import pandas as pd
from matplotlib.figure import Figure

from macropy.plots import (
    plot_forecast_metrics,
    plot_indicator_timeseries,
    plot_outlook_growth,
    plot_prediction_accuracy,
    plot_regime_bands,
    plot_risk_dashboard,
)
from macropy.presentation import style_kpi_snapshot, style_panelreg_summary


def test_outlook_plots_return_figures():
    snapshot = pd.DataFrame(
        {
            "annual_growth": [2.0, 1.0],
            "quarterly_growth": [2.5, 0.5],
        },
        index=["US", "DE"],
    )
    risks = pd.DataFrame(
        {
            "debt": [100.0, 60.0],
            "credit_gap": [-5.0, 2.0],
        },
        index=["US", "DE"],
    )
    assert isinstance(plot_outlook_growth(snapshot), Figure)
    assert isinstance(plot_risk_dashboard(risks), Figure)


def test_evaluation_plots_return_figures():
    index = pd.MultiIndex.from_product(
        [["US", "DE"], ["annual", "quarterly"]],
        names=["country", "model"],
    )
    scores = pd.DataFrame({"RMSE": [1.0, 0.8, 1.2, 0.9]}, index=index)
    predictions = pd.DataFrame(
        {
            "dataset": ["annual", "annual", "quarterly", "quarterly"],
            "actual": [1.0, -1.0, 2.0, -2.0],
            "prediction": [0.8, -0.7, 2.2, -1.8],
        }
    )
    assert isinstance(plot_forecast_metrics(scores), Figure)
    assert isinstance(plot_prediction_accuracy(predictions), Figure)


def test_timeseries_plots_accept_quarterly_periods():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2023Q1", periods=6, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"GROWTH": [1.0, 2.0, -1.0, 0.5, 1.5, 2.0]}, index=index)
    regimes = pd.Series(
        ["expansion", "expansion", "recession", "recovery", "expansion", "expansion"],
        index=index,
    )
    assert isinstance(plot_indicator_timeseries(panel, "GROWTH"), Figure)
    assert isinstance(plot_regime_bands(panel, "US", "GROWTH", regimes), Figure)


def test_style_helpers_have_non_plot_names():
    assert callable(style_kpi_snapshot)
    assert callable(style_panelreg_summary)
