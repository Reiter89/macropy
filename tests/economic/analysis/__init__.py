"""Tests for RecessionProbability, GrowthAtRisk, and DebtDynamics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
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


def make_panel(n_countries: int = 3, n_years: int = 25, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    growth = rng.standard_normal(size) * 2 + 2.0
    df = pd.DataFrame(
        {
            "NGDP_RPCH": growth,
            "PCPIPCH": rng.standard_normal(size) + 2.0,
            "LUR": rng.uniform(4, 12, size),
            "GGXWDG_NGDP": rng.uniform(30, 100, size),
            "GGXONLB_NGDP": rng.uniform(-10, 5, size),
            "BCA_NGDPD": rng.uniform(-5, 5, size),
        },
        index=idx,
    )
    return df


def make_regime_series(panel: pd.DataFrame) -> pd.Series:
    """Return a MultiIndex Series with 'recession'/'expansion' regime labels."""
    rng = np.random.default_rng(0)
    size = len(panel)
    values = np.where(rng.standard_normal(size) < -1.0, "recession", "expansion")
    return pd.Series(values, index=panel.index, name="regime")


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

from macropy.analysis.economic.vulnerability import (  # noqa: E402
    DebtDynamics,
    GrowthAtRisk,
    RecessionProbability,
)

# ===========================================================================
# RecessionProbability
# ===========================================================================


class TestRecessionProbabilityImport:
    def test_import(self):
        assert RecessionProbability is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0], "LUR": [5.0, 6.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            RecessionProbability(flat, leading_indicators=["LUR"])

    def test_rejects_missing_column(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            RecessionProbability(panel, leading_indicators=["NONEXISTENT"])


class TestRecessionProbabilityFit:
    @needs_statsmodels
    def test_fit_returns_model(self):
        panel = make_panel()
        regimes = make_regime_series(panel)
        rp = RecessionProbability(panel, leading_indicators=["LUR", "PCPIPCH"])
        rp.fit(regimes)
        assert len(rp.fitted_countries()) > 0

    @needs_statsmodels
    def test_predict_proba_returns_dataframe(self):
        panel = make_panel()
        regimes = make_regime_series(panel)
        rp = RecessionProbability(panel, leading_indicators=["LUR", "PCPIPCH"])
        rp.fit(regimes)
        probs = rp.predict_proba()
        assert isinstance(probs, pd.DataFrame)
        assert "recession_prob" in probs.columns
        assert (probs["recession_prob"] >= 0).all() and (
            probs["recession_prob"] <= 1
        ).all()

    @needs_statsmodels
    def test_predict_raises_before_fit(self):
        panel = make_panel()
        rp = RecessionProbability(panel, leading_indicators=["LUR"])
        with pytest.raises(RuntimeError, match="fit"):
            rp.predict_proba()


# ===========================================================================
# GrowthAtRisk
# ===========================================================================


class TestGrowthAtRiskImport:
    def test_import(self):
        assert GrowthAtRisk is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0], "LUR": [5.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            GrowthAtRisk(flat, conditions_cols=["LUR"])


class TestGrowthAtRiskFit:
    @needs_statsmodels
    def test_fit_returns_data(self):
        panel = make_panel()
        gar = GrowthAtRisk(panel, conditions_cols=["LUR", "PCPIPCH"])
        gar.fit()
        assert len(gar.fitted_countries()) > 0

    @needs_statsmodels
    def test_fan_chart_data_columns(self):
        panel = make_panel()
        gar = GrowthAtRisk(panel, conditions_cols=["LUR", "PCPIPCH"])
        gar.fit()
        countries = gar.fitted_countries()
        if countries:
            fan = gar.fan_chart_data()
            assert not fan.empty
            for col in ("q10", "q25", "q50", "q75", "q90"):
                assert col in fan.columns, f"Missing column '{col}'"


# ===========================================================================
# DebtDynamics
# ===========================================================================


class TestDebtDynamicsImport:
    def test_import(self):
        assert DebtDynamics is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"GGXWDG_NGDP": [60.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            DebtDynamics(flat)

    def test_rejects_missing_debt_col(self):
        panel = make_panel()
        panel = panel.drop(columns=["GGXWDG_NGDP"])
        with pytest.raises(ValueError, match="not found"):
            DebtDynamics(panel)


class TestDebtDynamicsCompute:
    def test_r_minus_g_returns_series(self):
        panel = make_panel()
        dd = DebtDynamics(panel)
        rg = dd.r_minus_g()
        assert isinstance(rg, pd.DataFrame)
        assert "r_minus_g" in rg.columns

    def test_required_primary_balance_returns_dataframe(self):
        panel = make_panel()
        dd = DebtDynamics(panel)
        rpb = dd.required_primary_balance(target_debt_ratio=60.0)
        assert isinstance(rpb, pd.DataFrame)
        assert "required_pb_at_target" in rpb.columns

    def test_stress_test_returns_dataframe(self):
        panel = make_panel()
        dd = DebtDynamics(panel)
        result = dd.stress_test(r_shock=2.0, g_shock=-2.0, years_ahead=5)
        assert isinstance(result, pd.DataFrame)
        assert "stressed_debt" in result.columns
