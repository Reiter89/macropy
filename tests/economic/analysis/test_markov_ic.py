"""Tests for Markov state-count selection (select_n_states, ic_table)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Panel factory
# ---------------------------------------------------------------------------


def make_panel(n_countries: int = 3, n_years: int = 30, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {"NGDP_RPCH": rng.standard_normal(size) * 2.0 + 2.5},
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Skip if statsmodels is unavailable
# ---------------------------------------------------------------------------

statsmodels = pytest.importorskip("statsmodels", reason="statsmodels not installed")

from macropy.analysis.economic.markov import MarkovRegimeDetector  # noqa: E402

# ===========================================================================
# select_n_states
# ===========================================================================


class TestSelectNStates:
    @pytest.fixture
    def detector(self):
        panel = make_panel(n_countries=2, n_years=30, seed=7)
        return MarkovRegimeDetector(panel, growth_col="NGDP_RPCH", n_states=2)

    def test_select_n_states_returns_dict(self, detector):
        result = detector.select_n_states("US", n_states_range=(2, 3), ic="bic")
        assert isinstance(result, dict)
        assert "ic_table" in result
        assert "best_n_states" in result
        assert "ic_used" in result

    def test_ic_table_has_expected_columns(self, detector):
        result = detector.select_n_states("US", n_states_range=(2, 3), ic="bic")
        tbl = result["ic_table"]
        assert isinstance(tbl, pd.DataFrame)
        assert "n_states" in tbl.columns
        assert "bic" in tbl.columns
        assert "aic" in tbl.columns
        assert "llf" in tbl.columns

    def test_best_n_states_in_range(self, detector):
        result = detector.select_n_states("US", n_states_range=(2, 3), ic="bic")
        best = result["best_n_states"]
        assert 2 <= best <= 3

    def test_ic_used_propagated(self, detector):
        result = detector.select_n_states("US", n_states_range=(2, 3), ic="aic")
        assert result["ic_used"] == "aic"

    def test_unknown_country_raises(self, detector):
        with pytest.raises(ValueError, match="NONEXISTENT"):
            detector.select_n_states("NONEXISTENT", n_states_range=(2, 3))

    def test_range_of_one(self, detector):
        # Single k in range should still work
        result = detector.select_n_states("US", n_states_range=(2, 2), ic="bic")
        assert result["best_n_states"] == 2


# ===========================================================================
# ic_table (on fitted models)
# ===========================================================================


class TestICTable:
    @pytest.fixture
    def fitted_detector(self):
        panel = make_panel(n_countries=1, n_years=30, seed=7)
        det = MarkovRegimeDetector(panel, growth_col="NGDP_RPCH", n_states=2)
        det.fit()
        return det

    def test_ic_table_returns_dataframe(self, fitted_detector):
        tbl = fitted_detector.ic_table(ic="bic")
        assert isinstance(tbl, pd.DataFrame)

    def test_ic_table_columns(self, fitted_detector):
        tbl = fitted_detector.ic_table(ic="bic")
        assert "aic" in tbl.columns
        assert "bic" in tbl.columns
        assert "llf" in tbl.columns
        assert "n_obs" in tbl.columns

    def test_ic_table_index_is_countries(self, fitted_detector):
        tbl = fitted_detector.ic_table()
        assert "US" in tbl.index

    def test_ic_table_empty_before_fit(self):
        panel = make_panel(n_countries=2, n_years=30, seed=7)
        det = MarkovRegimeDetector(panel, growth_col="NGDP_RPCH", n_states=2)
        tbl = det.ic_table()
        assert isinstance(tbl, pd.DataFrame)
        assert len(tbl) == 0
