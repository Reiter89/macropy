"""Tests for PanelReg.

These tests use a minimal panel to check input validation and result interface.
The actual model fit requires either linearmodels or statsmodels; tests are
conditionally skipped when neither is available.
"""

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.modelling.supervised.panel_reg import PanelReg, PanelRegResult

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def make_panel(n_countries=4, n_years=10, seed=42):
    """Build a minimal MultiIndex panel suitable for regression."""
    rng = np.random.default_rng(seed)
    countries = [f"C{i}" for i in range(n_countries)]
    years = list(range(2010, 2010 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "Y": rng.standard_normal(size),
            "X1": rng.standard_normal(size),
            "X2": rng.standard_normal(size),
        },
        index=idx,
    )
    return df


_HAS_BACKEND = False
try:
    import linearmodels  # noqa: F401

    _HAS_BACKEND = True
except ImportError:
    pass
try:
    import statsmodels  # noqa: F401

    _HAS_BACKEND = True
except ImportError:
    pass

needs_backend = pytest.mark.skipif(
    not _HAS_BACKEND,
    reason="PanelReg requires linearmodels or statsmodels",
)


# ======================================================================
# Validation
# ======================================================================


class TestPanelRegValidation:
    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"Y": [1, 2], "X1": [3, 4]})
        with pytest.raises(ValueError, match="MultiIndex"):
            PanelReg(flat, "Y", ["X1"])

    def test_rejects_missing_dependent(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="Columns not found"):
            PanelReg(panel, "MISSING", ["X1"])

    def test_rejects_missing_regressor(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="Columns not found"):
            PanelReg(panel, "Y", ["X1", "MISSING"])

    def test_rejects_invalid_effects(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="Invalid effects"):
            PanelReg(panel, "Y", ["X1"], effects="cross")

    def test_valid_effects_accepted(self):
        panel = make_panel()
        for eff in ("entity", "time", "twoway"):
            assert PanelReg(panel, "Y", ["X1"], effects=eff) is not None


# ======================================================================
# Fit and result interface (requires a backend)
# ======================================================================


class TestPanelRegFit:
    @needs_backend
    def test_fit_returns_result(self):
        panel = make_panel()
        result = PanelReg(panel, "Y", ["X1", "X2"], effects="entity").fit()
        assert isinstance(result, PanelRegResult)

    @needs_backend
    def test_coefficients_has_expected_columns(self):
        panel = make_panel()
        result = PanelReg(panel, "Y", ["X1", "X2"], effects="entity").fit()
        coefs = result.coefficients()
        for col in ("coef", "std_err", "t_stat", "p_value"):
            assert col in coefs.columns

    @needs_backend
    def test_r_squared_in_range(self):
        panel = make_panel()
        result = PanelReg(panel, "Y", ["X1", "X2"], effects="entity").fit()
        r2 = result.r_squared()
        assert 0.0 <= r2 <= 1.0

    @needs_backend
    def test_summary_table_is_string(self):
        panel = make_panel()
        result = PanelReg(panel, "Y", ["X1"], effects="entity").fit()
        assert isinstance(result.summary_table(), str)

    @needs_backend
    def test_raw_property_not_none(self):
        panel = make_panel()
        result = PanelReg(panel, "Y", ["X1"], effects="entity").fit()
        assert result.raw is not None


# ======================================================================
# No-backend raises ImportError
# ======================================================================


class TestPanelRegNoBackend:
    """When neither backend is present, fit() should raise ImportError.
    This test only runs when both backends are absent."""

    @pytest.mark.skipif(_HAS_BACKEND, reason="backend is present, skip no-backend test")
    def test_fit_raises_import_error(self):
        panel = make_panel()
        reg = PanelReg(panel, "Y", ["X1"])
        with pytest.raises(ImportError, match="linearmodels"):
            reg.fit()
