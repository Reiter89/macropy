"""Tests for VARForecast and IRFResult.

All tests are skipped when statsmodels is not installed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

statsmodels = pytest.importorskip("statsmodels", reason="statsmodels not installed")

from macropy.analysis.modelling.forecasting.var import (  # noqa: E402
    IRFResult,
    VARForecast,
)

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def make_panel(n_countries: int = 3, n_years: int = 25, seed: int = 0) -> pd.DataFrame:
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
            "PCPIPCH": rng.standard_normal(size) + 2.0,
            "LUR": rng.standard_normal(size) + 5.0,
        },
        index=idx,
    )
    return df


# ======================================================================
# Validation
# ======================================================================


class TestVARForecastValidation:
    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
        with pytest.raises(ValueError, match="MultiIndex"):
            VARForecast(flat, indicators=["A", "B"])

    def test_rejects_single_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="at least 2"):
            VARForecast(panel, indicators=["NGDP_RPCH"])

    def test_rejects_missing_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            VARForecast(panel, indicators=["NGDP_RPCH", "MISSING"])


# ======================================================================
# fit_predict
# ======================================================================


class TestVARForecastFitPredict:
    def test_returns_dataframe(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        result = vf.fit_predict()
        assert isinstance(result, pd.DataFrame)

    def test_forecast_columns_present(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        result = vf.fit_predict()
        for col in ("NGDP_RPCH", "PCPIPCH", "NGDP_RPCH_lower", "PCPIPCH_upper"):
            assert col in result.columns

    def test_horizon_rows_per_country(self):
        panel = make_panel()
        horizon = 3
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=horizon)
        result = vf.fit_predict()
        for country in vf.fitted_countries:
            n = len(result.loc[country])
            assert n == horizon

    def test_forecast_years_after_last_obs(self):
        panel = make_panel()
        last_year = int(panel.index.get_level_values("TIME_PERIOD").max())
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        result = vf.fit_predict()
        for yr in result.index.get_level_values("TIME_PERIOD"):
            assert int(yr) > last_year

    def test_subset_ref_areas(self):
        panel = make_panel()
        vf = VARForecast(
            panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3, ref_areas=["US"]
        )
        vf.fit_predict()
        assert vf.fitted_countries == ["US"]

    def test_min_obs_skips_short_series(self):
        panel = make_panel(n_years=10)
        vf = VARForecast(
            panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3, min_obs=20
        )
        result = vf.fit_predict()
        assert len(result) == 0 or len(vf.fitted_countries) == 0


# ======================================================================
# summary
# ======================================================================


class TestVARForecastSummary:
    def test_summary_before_fit_raises(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"])
        with pytest.raises(RuntimeError):
            vf.summary()

    def test_summary_columns(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        summ = vf.summary()
        for col in ("selected_lags", "aic", "bic", "hqic"):
            assert col in summ.columns

    def test_summary_index_is_countries(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        summ = vf.summary()
        assert set(summ.index).issubset({"US", "DE", "JP"})


# ======================================================================
# IRF
# ======================================================================


class TestVARForecastIRF:
    def test_irf_before_fit_raises(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"])
        with pytest.raises(KeyError):
            vf.irf("US")

    def test_irf_returns_irf_result(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        country = vf.fitted_countries[0]
        irf = vf.irf(country, periods=5)
        assert isinstance(irf, IRFResult)

    def test_irf_responses_dataframe_shape(self):
        panel = make_panel()
        periods = 5
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        country = vf.fitted_countries[0]
        irf = vf.irf(country, periods=periods)
        # response() returns periods+1 rows (impact at 0)
        resp = irf.responses()
        assert len(resp) == periods + 1

    def test_irf_single_response_series(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        country = vf.fitted_countries[0]
        irf = vf.irf(country, periods=5)
        s = irf.response("NGDP_RPCH", "PCPIPCH")
        assert isinstance(s, pd.Series)
        assert len(s) == 6  # periods + 1

    def test_irf_raw_is_not_none(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        country = vf.fitted_countries[0]
        irf = vf.irf(country, periods=5)
        assert irf.raw is not None


# ======================================================================
# Granger causality
# ======================================================================


class TestVARForecastGranger:
    def test_granger_returns_dict(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        country = vf.fitted_countries[0]
        result = vf.granger_causality(country, caused="NGDP_RPCH", causing="PCPIPCH")
        for key in ("f_stat", "p_value", "df_denom", "lag"):
            assert key in result

    def test_granger_p_value_in_range(self):
        panel = make_panel()
        vf = VARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], horizon=3)
        vf.fit_predict()
        country = vf.fitted_countries[0]
        result = vf.granger_causality(country, caused="NGDP_RPCH", causing="PCPIPCH")
        assert 0.0 <= result["p_value"] <= 1.0
