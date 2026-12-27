"""Tests for GMMPanel and GMMResult (Arellano-Bond dynamic GMM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Panel factory
# ---------------------------------------------------------------------------


def make_panel(n_countries: int = 6, n_years: int = 30, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic balanced panel suitable for GMM."""
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP", "GB", "IT"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    # Simple AR(1) with an exogenous covariate
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2.0 + 2.5,
            "PCPIPCH": rng.standard_normal(size) + 2.0,
            "LUR": rng.uniform(4.0, 12.0, size),
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

from macropy.analysis.modelling.supervised.gmm import (  # noqa: E402
    GMMPanel,
    GMMResult,
)

# ===========================================================================
# Import and basic validation
# ===========================================================================


class TestGMMImport:
    def test_import(self):
        assert GMMPanel is not None
        assert GMMResult is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0], "PCPIPCH": [2.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            GMMPanel(flat, dependent="NGDP_RPCH", regressors=["PCPIPCH"])

    def test_rejects_missing_dependent(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            GMMPanel(panel, dependent="MISSING", regressors=["PCPIPCH"])

    def test_rejects_missing_regressor(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            GMMPanel(panel, dependent="NGDP_RPCH", regressors=["MISSING"])

    def test_invalid_estimator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="estimator"):
            GMMPanel(
                panel,
                dependent="NGDP_RPCH",
                regressors=["PCPIPCH"],
                estimator="bad_estimator",
            )


# ===========================================================================
# Fit â€” numpy fallback (no linearmodels required)
# ===========================================================================


class TestGMMFit:
    @pytest.fixture
    def gmm(self):
        panel = make_panel(n_countries=6, n_years=30, seed=42)
        return GMMPanel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["PCPIPCH", "LUR"],
            lags=1,
            estimator="difference",
            max_lags_instruments=3,
            time_effects=False,
            min_obs=15,
        )

    def test_fit_returns_gmm_result(self, gmm):
        result = gmm.fit()
        assert isinstance(result, GMMResult)

    def test_coefficients_are_series(self, gmm):
        result = gmm.fit()
        assert isinstance(result.coefficients, pd.Series)

    def test_std_errors_shape(self, gmm):
        result = gmm.fit()
        assert result.std_errors.shape == result.coefficients.shape

    def test_t_stats_shape(self, gmm):
        result = gmm.fit()
        assert result.t_stats.shape == result.coefficients.shape

    def test_p_values_bounded(self, gmm):
        result = gmm.fit()
        pv = result.p_values.dropna()
        assert (pv >= 0.0).all()
        assert (pv <= 1.0).all()

    def test_n_obs_positive(self, gmm):
        result = gmm.fit()
        assert result.n_obs > 0

    def test_n_groups_positive(self, gmm):
        result = gmm.fit()
        assert result.n_groups > 0

    def test_estimator_label(self, gmm):
        result = gmm.fit()
        assert result.estimator in ("difference", "system")


# ===========================================================================
# GMMResult methods
# ===========================================================================


class TestGMMResult:
    @pytest.fixture
    def result(self):
        panel = make_panel(n_countries=6, n_years=30, seed=99)
        gmm = GMMPanel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["PCPIPCH"],
            lags=1,
            estimator="difference",
            max_lags_instruments=3,
            time_effects=False,
        )
        return gmm.fit()

    def test_summary_returns_dataframe(self, result):
        s = result.summary()
        assert isinstance(s, pd.DataFrame)
        assert "coef" in s.columns
        assert "std_err" in s.columns

    def test_ar_test_returns_dict(self, result):
        ar = result.ar_test()
        assert isinstance(ar, dict)
        assert "ar1_stat" in ar
        assert "ar2_stat" in ar

    def test_sargan_test_returns_dict(self, result):
        sargan = result.sargan_test()
        assert isinstance(sargan, dict)
        assert "statistic" in sargan
        assert "p_value" in sargan

    def test_sargan_p_value_bounded(self, result):
        sargan = result.sargan_test()
        p = sargan["p_value"]
        assert 0.0 <= p <= 1.0

    def test_repr(self, result):
        r = repr(result)
        assert "GMMResult" in r

    def test_summary_index_matches_coefficients(self, result):
        s = result.summary()
        assert list(s.index) == list(result.coefficients.index)
