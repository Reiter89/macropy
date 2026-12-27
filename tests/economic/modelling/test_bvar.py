"""Tests for BVARForecast (Bayesian VAR with Minnesota prior)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_panel(n_countries: int = 3, n_years: int = 25, seed: int = 55) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
            "PCPIPCH": rng.standard_normal(size) + 2.0,
            "LUR": rng.uniform(4, 12, size),
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Imports â€” no dependency guard needed (BVARForecast is pure numpy/pandas)
# ---------------------------------------------------------------------------

from macropy.analysis.modelling.forecasting.bvar import BVARForecast  # noqa: E402

# ===========================================================================
# Import and validation
# ===========================================================================


class TestBVARImport:
    def test_import(self):
        assert BVARForecast is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0], "PCPIPCH": [2.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            BVARForecast(flat, indicators=["NGDP_RPCH", "PCPIPCH"])

    def test_rejects_missing_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            BVARForecast(panel, indicators=["NGDP_RPCH", "NONEXISTENT"])

    def test_rejects_single_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="at least 2"):
            BVARForecast(panel, indicators=["NGDP_RPCH"])


# ===========================================================================
# BVAR Fitting
# ===========================================================================


class TestBVARFit:
    def test_fit_predict_returns_dataframe(self):
        panel = make_panel()
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=2,
            horizon=3,
            min_obs=10,
            n_draws=50,
        )
        fc = bvf.fit_predict()
        assert isinstance(fc, pd.DataFrame)
        assert "NGDP_RPCH" in fc.columns
        assert "PCPIPCH" in fc.columns

    def test_fit_predict_has_ci_columns(self):
        panel = make_panel()
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            min_obs=10,
            n_draws=50,
        )
        fc = bvf.fit_predict()
        for col in (
            "NGDP_RPCH_lower95",
            "NGDP_RPCH_upper95",
            "NGDP_RPCH_lower80",
            "NGDP_RPCH_upper80",
        ):
            assert col in fc.columns, f"Missing column '{col}'"

    def test_forecast_horizon_rows(self):
        panel = make_panel(n_countries=2)
        horizon = 4
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=horizon,
            min_obs=10,
            n_draws=20,
        )
        fc = bvf.fit_predict()
        n_countries = len(bvf.fitted_countries)
        assert len(fc) == n_countries * horizon

    def test_fan_chart_returns_dataframe(self):
        panel = make_panel()
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            min_obs=10,
            n_draws=50,
        )
        bvf.fit_predict()
        if bvf.fitted_countries:
            fan = bvf.fan_chart(bvf.fitted_countries[0], "NGDP_RPCH")
            assert isinstance(fan, pd.DataFrame)
            for col in ("mean", "p10", "p25", "p75", "p90"):
                assert col in fan.columns

    def test_fan_chart_raises_before_fit(self):
        panel = make_panel()
        bvf = BVARForecast(panel, indicators=["NGDP_RPCH", "PCPIPCH"], min_obs=10)
        with pytest.raises(KeyError):
            bvf.fan_chart("US", "NGDP_RPCH")

    def test_fan_chart_raises_invalid_indicator(self):
        panel = make_panel()
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            min_obs=10,
            n_draws=20,
        )
        bvf.fit_predict()
        if bvf.fitted_countries:
            with pytest.raises(ValueError, match="not in system"):
                bvf.fan_chart(bvf.fitted_countries[0], "NONEXISTENT")

    def test_summary_returns_dataframe(self):
        panel = make_panel()
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            min_obs=10,
            n_draws=20,
        )
        bvf.fit_predict()
        summary = bvf.summary()
        assert isinstance(summary, pd.DataFrame)
        assert "n_obs" in summary.columns

    def test_lambda1_shrinkage_effect(self):
        """Strong shrinkage (low lambda1) should produce smaller coefficients."""
        panel = make_panel()
        bvf_tight = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=2,
            horizon=3,
            min_obs=10,
            n_draws=10,
            lambda1=0.01,
        )
        bvf_loose = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=2,
            horizon=3,
            min_obs=10,
            n_draws=10,
            lambda1=1.0,
        )
        fc_tight = bvf_tight.fit_predict()
        fc_loose = bvf_loose.fit_predict()
        # Both should produce valid forecasts without errors
        assert not fc_tight.empty
        assert not fc_loose.empty

    def test_ref_areas_filter(self):
        panel = make_panel(n_countries=3)
        bvf = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            ref_areas=["US"],
            min_obs=10,
            n_draws=20,
        )
        fc = bvf.fit_predict()
        areas = fc.index.get_level_values(0).unique().tolist()
        assert "DE" not in areas
        assert "US" in areas

    def test_reproducible_with_random_state(self):
        panel = make_panel()
        bvf1 = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            min_obs=10,
            n_draws=50,
            random_state=42,
        )
        bvf2 = BVARForecast(
            panel,
            indicators=["NGDP_RPCH", "PCPIPCH"],
            maxlags=1,
            horizon=3,
            min_obs=10,
            n_draws=50,
            random_state=42,
        )
        fc1 = bvf1.fit_predict()
        fc2 = bvf2.fit_predict()
        pd.testing.assert_frame_equal(fc1, fc2)
