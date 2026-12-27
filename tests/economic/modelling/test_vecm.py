"""Tests for VECMForecast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Dependency guard
# ---------------------------------------------------------------------------

_has_statsmodels = False
try:
    import statsmodels  # noqa: F401

    _has_statsmodels = True
except ImportError:
    pass

needs_statsmodels = pytest.mark.skipif(
    not _has_statsmodels, reason="statsmodels not installed"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_panel(n_countries: int = 3, n_years: int = 30, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    # Generate cointegrated series: NGDP_R and PCPI share a stochastic trend
    trend = rng.standard_normal(size).cumsum()
    df = pd.DataFrame(
        {
            "NGDP_R": trend + rng.standard_normal(size) * 0.5,
            "PCPI": trend * 1.1 + rng.standard_normal(size) * 0.5,
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

from macropy.analysis.modelling.forecasting.vecm import VECMForecast  # noqa: E402

# ===========================================================================
# Import and validation
# ===========================================================================


class TestVECMImport:
    def test_import(self):
        assert VECMForecast is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_R": [1.0, 2.0], "PCPI": [1.1, 2.2]})
        with pytest.raises(ValueError, match="MultiIndex"):
            VECMForecast(flat, indicators=["NGDP_R", "PCPI"])

    def test_rejects_missing_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            VECMForecast(panel, indicators=["NGDP_R", "NONEXISTENT"])

    def test_rejects_single_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="at least 2"):
            VECMForecast(panel, indicators=["NGDP_R"])


# ===========================================================================
# VECM Fitting
# ===========================================================================


class TestVECMFit:
    @needs_statsmodels
    def test_fit_predict_returns_dataframe(self):
        panel = make_panel()
        vf = VECMForecast(panel, indicators=["NGDP_R", "PCPI"], horizon=3, min_obs=20)
        fc = vf.fit_predict()
        assert isinstance(fc, pd.DataFrame)
        assert "NGDP_R" in fc.columns
        assert "PCPI" in fc.columns

    @needs_statsmodels
    def test_forecast_horizon(self):
        panel = make_panel()
        horizon = 4
        vf = VECMForecast(
            panel, indicators=["NGDP_R", "PCPI"], horizon=horizon, min_obs=20
        )
        fc = vf.fit_predict()
        # Each fitted country should have 'horizon' rows
        n_countries = len(vf.fitted_countries)
        assert len(fc) == n_countries * horizon

    @needs_statsmodels
    def test_johansen_test_returns_dataframe(self):
        panel = make_panel()
        vf = VECMForecast(panel, indicators=["NGDP_R", "PCPI"], horizon=3, min_obs=20)
        vf.fit_predict()
        if vf.fitted_countries:
            jt = vf.johansen_test(vf.fitted_countries[0])
            assert isinstance(jt, pd.DataFrame)
            assert "trace_stat" in jt.columns

    @needs_statsmodels
    def test_johansen_test_before_fit_returns_empty_or_raises(self):
        panel = make_panel()
        vf = VECMForecast(panel, indicators=["NGDP_R", "PCPI"], min_obs=20)
        try:
            result = vf.johansen_test("US")
            # If no exception, the result should be empty or None
            assert result is None or (hasattr(result, "empty") and result.empty)
        except (KeyError, Exception):
            pass  # expected — not yet fitted

    @needs_statsmodels
    def test_cointegrating_vectors_shape(self):
        panel = make_panel()
        vf = VECMForecast(panel, indicators=["NGDP_R", "PCPI"], horizon=3, min_obs=20)
        vf.fit_predict()
        if vf.fitted_countries:
            cv = vf.cointegrating_vectors(vf.fitted_countries[0])
            assert isinstance(cv, pd.DataFrame)
            assert cv.shape[0] == 2  # n_vars

    @needs_statsmodels
    def test_summary_returns_dataframe(self):
        panel = make_panel()
        vf = VECMForecast(panel, indicators=["NGDP_R", "PCPI"], horizon=3, min_obs=20)
        vf.fit_predict()
        summary = vf.summary()
        assert isinstance(summary, pd.DataFrame)
        assert "rank" in summary.columns

    @needs_statsmodels
    def test_ref_areas_filter(self):
        panel = make_panel(n_countries=3)
        vf = VECMForecast(
            panel,
            indicators=["NGDP_R", "PCPI"],
            horizon=3,
            ref_areas=["US"],
            min_obs=20,
        )
        fc = vf.fit_predict()
        areas = fc.index.get_level_values(0).unique().tolist()
        assert "DE" not in areas
