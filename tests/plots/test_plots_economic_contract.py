"""Contract tests for the supported economic plotting surface."""

import inspect

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

import macropy.plots as economic_plots
from macropy.config.plots.config_plots_economic import (
    FREQUENCY_STYLES,
    PHASE_COLORS,
    SOURCE_COLORS,
)

SUPPORTED_SINGLE_AXES = (
    "plot_indicator_timeseries",
    "plot_regime_bands",
    "plot_sigma_convergence",
    "plot_beta_convergence",
    "plot_economic_clock",
    "plot_panelreg_coefs",
    "plot_outlook_growth",
    "plot_risk_dashboard",
    "plot_forecast_metrics",
    "plot_prediction_accuracy",
    "plot_fci_heatmap",
    "plot_fci_timeseries",
    "plot_asset_class_tilts",
    "plot_sector_tilts_heatmap",
    "plot_sector_tilts_country",
    "plot_geographic_tilts",
)


@pytest.mark.parametrize("name", SUPPORTED_SINGLE_AXES)
def test_supported_plot_exports_preserve_real_signatures(name):
    function = getattr(economic_plots, name)
    signature = inspect.signature(function)
    assert function.__module__.startswith("macropy.plots.")
    assert "show" in signature.parameters
    assert "save_path" in signature.parameters
    assert "ax" in signature.parameters


def test_indicator_timeseries_accepts_consistent_countries_alias():
    index = pd.MultiIndex.from_product(
        [["US", "DE"], [2023, 2024]], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"Y": [1.0, 2.0, 3.0, 4.0]}, index=index)
    figure = economic_plots.plot_indicator_timeseries(panel, "Y", countries=["US"])
    assert isinstance(figure, Figure)
    assert [line.get_label() for line in figure.axes[0].lines] == ["US"]
    with pytest.raises(ValueError):
        economic_plots.plot_indicator_timeseries(
            panel, "Y", ref_areas=["US"], countries=["US"]
        )


def test_economic_clock_reuses_embedded_axis():
    index = pd.MultiIndex.from_product(
        [["US"], [2023, 2024]], names=["REF_AREA", "TIME_PERIOD"]
    )
    clock = pd.DataFrame(
        {
            "growth_gap": [1.0, 2.0],
            "inflation_gap": [2.0, 1.5],
            "quadrant": ["expansion", "expansion"],
        },
        index=index,
    )
    host, ax = plt.subplots()
    returned = economic_plots.plot_economic_clock(clock, ax=ax)
    assert returned is host
    assert returned.axes[0] is ax


def test_economic_theme_has_stable_semantics():
    assert {"expansion", "recovery", "slowdown", "recession"}.issubset(PHASE_COLORS)
    assert {"IMF", "IMF_QUARTERLY", "BIS", "OECD"}.issubset(SOURCE_COLORS)
    assert set(FREQUENCY_STYLES) == {"A", "Q"}


def test_allocation_heatmaps_reuse_embedded_axes():
    index = pd.MultiIndex.from_product(
        [["US", "DE"], [2023, 2024]], names=["REF_AREA", "TIME_PERIOD"]
    )
    frame = pd.DataFrame(
        {
            "fci": [0.2, -0.1, 0.4, 0.1],
            "ac__equities_broad": [1.0, 1.0, -1.0, -1.0],
            "sec__financials": [0.5, 0.5, -0.5, -0.5],
            "geo__north_america": [1.0, 1.0, 0.0, 0.0],
        },
        index=index,
    )
    calls = (
        (economic_plots.plot_fci_heatmap, {"panel_fci": frame, "start_year": 2023}),
        (economic_plots.plot_fci_timeseries, {"panel_fci": frame}),
        (economic_plots.plot_asset_class_tilts, {"suggestion_df": frame, "year": 2024}),
        (
            economic_plots.plot_sector_tilts_heatmap,
            {"suggestion_df": frame, "year": 2024},
        ),
        (economic_plots.plot_geographic_tilts, {"suggestion_df": frame, "year": 2024}),
    )
    for function, kwargs in calls:
        host, ax = plt.subplots()
        assert function(**kwargs, ax=ax) is host


def test_table_styles_are_not_plot_exports():
    assert "style_kpi_snapshot" not in economic_plots.__all__
    assert "style_panelreg_summary" not in economic_plots.__all__
