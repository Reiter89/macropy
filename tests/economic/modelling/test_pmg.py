"""Tests for PMGModel / PMGResult (Pooled Mean Group estimator)."""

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


def make_panel(n_countries: int = 4, n_years: int = 25, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP", "GB", "IT"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
            "GGXWDG_NGDP": rng.uniform(30, 100, size),
            "BCA_NGDPD": rng.uniform(-8, 8, size),
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

from macropy.analysis.modelling.supervised.pmg import (  # noqa: E402
    PMGModel,
    PMGResult,
)

# ===========================================================================
# Import and validation
# ===========================================================================


class TestPMGImport:
    def test_import(self):
        assert PMGModel is not None
        assert PMGResult is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0], "GGXWDG_NGDP": [60.0, 65.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            PMGModel(flat, dependent="NGDP_RPCH", regressors=["GGXWDG_NGDP"])

    def test_rejects_missing_column(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            PMGModel(panel, dependent="NGDP_RPCH", regressors=["NONEXISTENT"])

    def test_rejects_invalid_estimator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="estimator"):
            PMGModel(
                panel,
                dependent="NGDP_RPCH",
                regressors=["GGXWDG_NGDP"],
                estimator="invalid",
            )


# ===========================================================================
# PMG fitting
# ===========================================================================


class TestPMGFit:
    @needs_statsmodels
    def test_mg_fit_returns_result(self):
        panel = make_panel(n_countries=3, n_years=25)
        mod = PMGModel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["GGXWDG_NGDP"],
            estimator="mg",
            lags=1,
            min_obs=10,
        )
        result = mod.fit()
        assert isinstance(result, PMGResult)
        assert result.estimator == "mg"

    @needs_statsmodels
    def test_pmg_fit_returns_result(self):
        panel = make_panel(n_countries=3, n_years=25)
        mod = PMGModel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["GGXWDG_NGDP"],
            estimator="pmg",
            lags=1,
            min_obs=10,
        )
        result = mod.fit()
        assert isinstance(result, PMGResult)
        assert result.estimator == "pmg"

    @needs_statsmodels
    def test_long_run_coefficients_dataframe(self):
        panel = make_panel(n_countries=3, n_years=25)
        mod = PMGModel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["GGXWDG_NGDP"],
            estimator="mg",
            min_obs=10,
        )
        result = mod.fit()
        lr = result.long_run_coefficients()
        assert isinstance(lr, pd.DataFrame)
        assert "coef" in lr.columns
        assert "std_err" in lr.columns
        assert "t_stat" in lr.columns

    @needs_statsmodels
    def test_hausman_test_returns_dict(self):
        panel = make_panel(n_countries=3, n_years=25)
        mod = PMGModel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["GGXWDG_NGDP"],
            estimator="pmg",
            min_obs=10,
        )
        result = mod.fit()
        ht = result.hausman_test()
        assert isinstance(ht, dict)
        assert "statistic" in ht
        assert "p_value" in ht
        assert "conclusion" in ht

    @needs_statsmodels
    def test_n_countries_positive(self):
        panel = make_panel(n_countries=4, n_years=25)
        mod = PMGModel(
            panel,
            dependent="NGDP_RPCH",
            regressors=["GGXWDG_NGDP"],
            estimator="mg",
            min_obs=10,
        )
        result = mod.fit()
        assert result.n_countries >= 2
