"""Smoke tests for macropy.plots.* plot functions.

All functions are tested with synthetic panel data and no display.
The conftest.py in tests/plots/ sets the Agg backend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# Helpers — synthetic panel in canonical MultiIndex(REF_AREA, TIME_PERIOD)
# ---------------------------------------------------------------------------


def _make_panel(
    countries=("US", "DE", "FR", "JP", "GB"),
    years=tuple(range(2015, 2023)),
    indicators=("NGDP_R", "PCPI", "BCA_NGDPD"),
    seed=42,
) -> pd.DataFrame:
    """Return a minimal synthetic IMF-style panel."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    data = {ind: rng.uniform(1, 10, size=len(idx)) for ind in indicators}
    return pd.DataFrame(data, index=idx)


@pytest.fixture(scope="module")
def panel():
    return _make_panel()


# ---------------------------------------------------------------------------
# timeseries module
# ---------------------------------------------------------------------------


class TestPlotIndicatorTimeseries:
    def test_returns_figure(self, panel):
        from macropy.plots import plot_indicator_timeseries

        fig = plot_indicator_timeseries(panel, "NGDP_R", show=False)
        assert isinstance(fig, Figure)

    def test_with_ref_areas(self, panel):
        from macropy.plots import plot_indicator_timeseries

        fig = plot_indicator_timeseries(
            panel, "NGDP_R", ref_areas=["US", "DE"], show=False
        )
        assert isinstance(fig, Figure)


class TestPlotGroupComparison:
    def test_returns_figure(self, panel):
        from macropy.plots import plot_group_comparison

        fig = plot_group_comparison(
            panel,
            "NGDP_R",
            groups={"G7": ["US", "DE", "FR", "JP", "GB"], "Other": ["FR"]},
            show=False,
        )
        assert isinstance(fig, Figure)


class TestPlotHeatmapSnapshot:
    def test_returns_figure(self, panel):
        from macropy.plots.economic.timeseries import plot_heatmap_snapshot

        fig = plot_heatmap_snapshot(panel, year=2019, show=False)
        assert isinstance(fig, Figure)

    def test_with_indicators(self, panel):
        from macropy.plots.economic.timeseries import plot_heatmap_snapshot

        fig = plot_heatmap_snapshot(
            panel, year=2020, indicators=["NGDP_R", "PCPI"], show=False
        )
        assert isinstance(fig, Figure)


class TestPlotRegimeBands:
    def test_returns_figure(self, panel):
        from macropy.plots.economic.timeseries import plot_regime_bands

        years = list(range(2015, 2023))
        countries = ["US"]
        idx = pd.MultiIndex.from_product(
            [countries, years], names=["REF_AREA", "TIME_PERIOD"]
        )
        regimes = pd.Series(
            [
                "expansion",
                "expansion",
                "slowdown",
                "recession",
                "recovery",
                "expansion",
                "expansion",
                "expansion",
            ],
            index=idx,
        )
        fig = plot_regime_bands(
            panel, country="US", indicator="NGDP_R", regimes=regimes, show=False
        )
        assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# convergence module
# ---------------------------------------------------------------------------


class TestPlotSigmaConvergence:
    def test_returns_figure(self, panel):
        from macropy.plots import plot_sigma_convergence

        fig = plot_sigma_convergence(panel, "NGDP_R", show=False)
        assert isinstance(fig, Figure)

    def test_with_group(self, panel):
        from macropy.plots import plot_sigma_convergence

        fig = plot_sigma_convergence(panel, "NGDP_R", group=["US", "DE"], show=False)
        assert isinstance(fig, Figure)


class TestPlotBetaConvergence:
    def test_returns_figure(self, panel):
        from macropy.plots import plot_beta_convergence

        fig = plot_beta_convergence(panel, "NGDP_R", show=False)
        assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# cross_country module
# ---------------------------------------------------------------------------


class TestPlotWorldBankComparison:
    def test_returns_figure(self, panel):
        from macropy.plots import plot_world_bank_comparison

        fig = plot_world_bank_comparison(panel, "NGDP_R", show=False)
        assert isinstance(fig, Figure)

    def test_with_countries(self, panel):
        from macropy.plots import plot_world_bank_comparison

        fig = plot_world_bank_comparison(
            panel, "NGDP_R", countries=["US", "DE"], show=False
        )
        assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# economic_clock module
# ---------------------------------------------------------------------------


def _make_clock_df(
    countries=("US", "DE"),
    years=tuple(range(2018, 2023)),
    seed=7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    n = len(idx)
    phases = rng.choice(["expansion", "recession", "recovery", "slowdown"], size=n)
    return pd.DataFrame(
        {
            "growth_gap": rng.uniform(-2, 2, n),
            "inflation_gap": rng.uniform(-1, 3, n),
            "quadrant": phases,
        },
        index=idx,
    )


class TestPlotEconomicClock:
    def test_returns_figure(self):
        from macropy.plots import plot_economic_clock

        df = _make_clock_df()
        fig = plot_economic_clock(df, show=False)
        assert isinstance(fig, Figure)

    def test_with_highlight_country(self):
        from macropy.plots import plot_economic_clock

        df = _make_clock_df()
        fig = plot_economic_clock(df, highlight_country="US", show=False)
        assert isinstance(fig, Figure)

    def test_empty_after_filter_raises(self):
        from macropy.plots import plot_economic_clock

        df = _make_clock_df()
        with pytest.raises(ValueError):
            plot_economic_clock(df, countries=["ZZ"], show=False)


# ---------------------------------------------------------------------------
# phase_forecast module
# ---------------------------------------------------------------------------


def _make_phase_forecast_data(
    countries=("US",),
    hist_years=tuple(range(2015, 2022)),
    fc_years=(2022, 2023),
    seed=3,
):
    """Return (historical_regimes, forecast_labels, panel) for plot_phase_forecast."""
    rng = np.random.default_rng(seed)
    phases = ["expansion", "slowdown", "recession", "recovery"]
    hist_idx = pd.MultiIndex.from_product(
        [countries, list(hist_years)], names=["REF_AREA", "TIME_PERIOD"]
    )
    hist_regimes = pd.Series(rng.choice(phases, size=len(hist_idx)), index=hist_idx)
    fc_idx = pd.MultiIndex.from_product(
        [countries, list(fc_years)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast_labels = pd.DataFrame(
        {"phase_label": rng.choice(phases, size=len(fc_idx))}, index=fc_idx
    )
    all_years = list(hist_years) + list(fc_years)
    panel_idx = pd.MultiIndex.from_product(
        [countries, all_years], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame(
        {"NGDP_R": rng.uniform(1, 10, size=len(panel_idx))}, index=panel_idx
    )
    return hist_regimes, forecast_labels, panel


class TestPlotPhaseForecast:
    def test_returns_figure(self):
        from macropy.plots.economic.phase_forecast import plot_phase_forecast

        hist_reg, fc_labels, panel = _make_phase_forecast_data()
        fig = plot_phase_forecast(
            hist_reg, fc_labels, panel, country="US", indicator="NGDP_R", show=False
        )
        assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# leading_indicator module — needs a stub CompositeLeadingIndicator
# ---------------------------------------------------------------------------


def _make_cli_scores(binary: bool = True) -> pd.DataFrame:
    countries = ["US", "DE"]
    years = list(range(2015, 2023))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    rng = np.random.default_rng(42)
    if binary:
        return pd.DataFrame(
            {
                "composite_score": rng.uniform(0, 1, len(idx)),
                "NGDP_R_score": rng.uniform(0, 1, len(idx)),
                "PCPI_score": rng.uniform(0, 1, len(idx)),
            },
            index=idx,
        )
    # multiclass: no composite_score column
    return pd.DataFrame(
        {
            "expansion": rng.uniform(0, 1, len(idx)),
            "recession": rng.uniform(0, 1, len(idx)),
        },
        index=idx,
    )


class _FakeCLI:
    """Minimal stub for CompositeLeadingIndicator."""

    def __init__(self, binary: bool = True):
        self.horizons = [1, 2]
        self._scores = _make_cli_scores(binary=binary)

    def predict(self, horizon=None) -> pd.DataFrame:
        return self._scores


class TestPlotCompositeLeadingIndicator:
    def test_binary_mode(self):
        from macropy.plots.economic.leading_indicator import (
            plot_composite_leading_indicator,
        )

        cli = _FakeCLI(binary=True)
        fig = plot_composite_leading_indicator(cli, countries=["US"], show=False)
        assert isinstance(fig, Figure)

    def test_multiclass_mode(self):
        from macropy.plots.economic.leading_indicator import (
            plot_composite_leading_indicator,
        )

        cli = _FakeCLI(binary=False)
        fig = plot_composite_leading_indicator(cli, countries=["US"], show=False)
        assert isinstance(fig, Figure)
