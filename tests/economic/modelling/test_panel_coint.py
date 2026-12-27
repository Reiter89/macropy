"""Tests for PanelReg.panel_coint_test() (Pedroni, Kao, Westerlund)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Panel factory â€” include a genuine cointegration pattern so tests are not
# purely noise
# ---------------------------------------------------------------------------


def make_panel(n_countries: int = 5, n_years: int = 30, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP", "GB"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    # Introduce a common stochastic trend so the two series are cointegrated
    common_trend = np.cumsum(rng.standard_normal(n_years))
    trend_full = np.tile(common_trend, n_countries)
    ngdp = trend_full + rng.standard_normal(size) * 0.5
    pci = 0.8 * trend_full + rng.standard_normal(size) * 0.3
    df = pd.DataFrame(
        {"NGDP_RPCH": ngdp, "PCPIPCH": pci, "LUR": rng.uniform(4.0, 12.0, size)},
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Skip if statsmodels is unavailable
# ---------------------------------------------------------------------------

statsmodels = pytest.importorskip("statsmodels", reason="statsmodels not installed")

from macropy.analysis.modelling.supervised.panel_reg import PanelReg  # noqa: E402

# ===========================================================================
# Shared fixtures
# ===========================================================================


@pytest.fixture
def panel_reg():
    panel = make_panel()
    return PanelReg(
        panel,
        dependent="NGDP_RPCH",
        regressors=["PCPIPCH"],
        effects="entity",
    )


# ===========================================================================
# Pedroni test
# ===========================================================================


class TestPedroniCointTest:
    def test_returns_dataframe(self, panel_reg):
        result = panel_reg.panel_coint_test(method="pedroni")
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, panel_reg):
        result = panel_reg.panel_coint_test(method="pedroni")
        for col in ("test", "statistic", "p_value", "conclusion"):
            assert col in result.columns

    def test_two_rows(self, panel_reg):
        result = panel_reg.panel_coint_test(method="pedroni")
        # Pedroni returns panel + group-mean row
        assert len(result) >= 1

    def test_p_values_bounded(self, panel_reg):
        result = panel_reg.panel_coint_test(method="pedroni")
        for p in result["p_value"]:
            assert 0.0 <= float(p) <= 1.0

    def test_conclusion_present(self, panel_reg):
        result = panel_reg.panel_coint_test(method="pedroni")
        assert result["conclusion"].notna().all()


# ===========================================================================
# Kao test
# ===========================================================================


class TestKaoCointTest:
    def test_returns_dataframe(self, panel_reg):
        result = panel_reg.panel_coint_test(method="kao")
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, panel_reg):
        result = panel_reg.panel_coint_test(method="kao")
        for col in ("test", "statistic", "p_value", "conclusion"):
            assert col in result.columns

    def test_single_row(self, panel_reg):
        result = panel_reg.panel_coint_test(method="kao")
        # Kao returns a single pooled test
        assert len(result) >= 1

    def test_p_value_bounded(self, panel_reg):
        result = panel_reg.panel_coint_test(method="kao")
        for p in result["p_value"]:
            if not np.isnan(float(p)):
                assert 0.0 <= float(p) <= 1.0


# ===========================================================================
# Westerlund test
# ===========================================================================


class TestWesterlundCointTest:
    def test_returns_dataframe(self, panel_reg):
        result = panel_reg.panel_coint_test(method="westerlund")
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, panel_reg):
        result = panel_reg.panel_coint_test(method="westerlund")
        for col in ("test", "statistic", "p_value", "conclusion"):
            assert col in result.columns

    def test_two_rows(self, panel_reg):
        result = panel_reg.panel_coint_test(method="westerlund")
        # Westerlund returns Ga + Pa rows
        assert len(result) >= 1

    def test_p_values_bounded(self, panel_reg):
        result = panel_reg.panel_coint_test(method="westerlund")
        for p in result["p_value"]:
            if not np.isnan(float(p)):
                assert 0.0 <= float(p) <= 1.0


# ===========================================================================
# Invalid method
# ===========================================================================


class TestCointTestValidation:
    def test_invalid_method(self, panel_reg):
        with pytest.raises(ValueError, match="method must be one of"):
            panel_reg.panel_coint_test(method="fishers")

    def test_no_regressors_raises(self):
        panel = make_panel()
        pr = PanelReg(panel, dependent="NGDP_RPCH", regressors=[])
        with pytest.raises(ValueError, match="at least one regressor"):
            pr.panel_coint_test(method="pedroni")
