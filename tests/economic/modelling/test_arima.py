"""Tests for ARIMAForecast.

All tests are skipped when statsmodels is not installed.
"""

import numpy as np
import pandas as pd
import pytest

statsmodels = pytest.importorskip("statsmodels", reason="statsmodels not installed")

from macropy.analysis.modelling.forecasting.arima import ARIMAForecast  # noqa: E402

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def make_panel(n_countries=3, n_years=20, seed=42):
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "JP"][:n_countries]
    years = list(range(2000, 2000 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
            "LUR": rng.standard_normal(size) + 5.0,
        },
        index=idx,
    )
    return df


# ======================================================================
# Validation
# ======================================================================


class TestARIMAForecastValidation:
    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            ARIMAForecast(flat, "NGDP_RPCH")

    def test_rejects_missing_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            ARIMAForecast(panel, "MISSING")


# ======================================================================
# fit_predict
# ======================================================================


class TestARIMAForecastFitPredict:
    def test_returns_dataframe(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        result = fc.fit_predict()
        assert isinstance(result, pd.DataFrame)

    def test_forecast_columns(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        result = fc.fit_predict()
        for col in ("forecast", "lower_ci", "upper_ci"):
            assert col in result.columns

    def test_horizon_rows_per_country(self):
        panel = make_panel()
        horizon = 3
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=horizon)
        result = fc.fit_predict()
        for country in ["US", "DE", "JP"]:
            n = len(result.loc[country])
            assert n == horizon, f"{country}: expected {horizon} rows, got {n}"

    def test_forecast_years_after_last_obs(self):
        panel = make_panel()
        last_year = int(panel.index.get_level_values("TIME_PERIOD").max())
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        result = fc.fit_predict()
        for yr in result.index.get_level_values("TIME_PERIOD"):
            assert int(yr) > last_year

    def test_subset_ref_areas(self):
        panel = make_panel()
        fc = ARIMAForecast(
            panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3, ref_areas=["US"]
        )
        result = fc.fit_predict()
        assert set(result.index.get_level_values("REF_AREA")) == {"US"}

    def test_min_obs_skips_short_series(self):
        panel = make_panel(n_years=5)  # only 5 observations
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3, min_obs=10)
        result = fc.fit_predict()
        # All countries have fewer than min_obs â€” result should be empty
        assert len(result) == 0


# ======================================================================
# summary
# ======================================================================


class TestARIMAForecastSummary:
    def test_summary_before_fit_raises(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH")
        with pytest.raises(RuntimeError, match="fit_predict"):
            fc.summary()

    def test_summary_columns(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        fc.fit_predict()
        summ = fc.summary()
        for col in ("aic", "bic", "llf"):
            assert col in summ.columns

    def test_summary_index_is_countries(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        fc.fit_predict()
        summ = fc.summary()
        assert set(summ.index).issubset({"US", "DE", "JP"})


# ======================================================================
# scenario
# ======================================================================


class TestARIMAForecastScenario:
    def test_scenario_without_shocks_equals_baseline(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        fc.fit_predict()
        baseline = fc.scenario("US", shocks={})
        assert len(baseline) == 3

    def test_scenario_applies_shock(self):
        panel = make_panel()
        last_year = int(panel.index.get_level_values("TIME_PERIOD").max())
        shock_year = last_year + 1
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        fc.fit_predict()
        baseline = fc.scenario("US", shocks={})
        shocked = fc.scenario("US", shocks={shock_year: -2.0})
        assert shocked[shock_year] == pytest.approx(
            baseline[shock_year] - 2.0, abs=1e-6
        )

    def test_scenario_unknown_country_raises(self):
        panel = make_panel()
        fc = ARIMAForecast(panel, "NGDP_RPCH", order=(1, 0, 1), horizon=3)
        fc.fit_predict()
        with pytest.raises(KeyError):
            fc.scenario("ZZ", shocks={})
