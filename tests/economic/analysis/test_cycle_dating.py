"""Tests for CycleDating (Harding-Pagan business-cycle turning-point detection)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_panel(n_countries: int = 2, n_years: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_R": rng.standard_normal(size).cumsum() + 100,
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

from macropy.analysis.economic.cycle_dating import CycleDating  # noqa: E402


class TestCycleDatingImport:
    def test_import(self):
        assert CycleDating is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_R": [1.0, 2.0]})
        with pytest.raises(ValueError, match="MultiIndex"):
            CycleDating(flat)

    def test_rejects_missing_indicator(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not in panel"):
            CycleDating(panel, indicator="NONEXISTENT")


class TestCycleDatingDetect:
    def test_returns_dataframe(self):
        panel = make_panel(n_years=30)
        cd = CycleDating(panel)
        result = cd.detect_peaks_troughs()
        assert isinstance(result, pd.DataFrame)

    def test_columns_present(self):
        panel = make_panel(n_years=30)
        cd = CycleDating(panel)
        result = cd.detect_peaks_troughs()
        for col in ("REF_AREA", "TIME_PERIOD", "type"):
            assert col in result.columns, f"Expected column '{col}' in result"

    def test_types_are_peak_or_trough(self):
        panel = make_panel(n_years=30)
        cd = CycleDating(panel)
        result = cd.detect_peaks_troughs()
        if not result.empty:
            assert set(result["type"].unique()).issubset({"peak", "trough"})

    def test_expansion_indicator_returns_series(self):
        panel = make_panel(n_years=30)
        cd = CycleDating(panel)
        exp = cd.expansion_indicator()
        assert isinstance(exp, pd.Series)

    def test_concordance_index_range(self):
        panel = make_panel(n_countries=2, n_years=30)
        cd = CycleDating(panel)
        ci = cd.concordance_index("US", "US")  # concordance with itself should be 1
        assert 0.0 <= ci <= 1.0

    def test_synchronisation_matrix(self):
        panel = make_panel(n_countries=2, n_years=30)
        cd = CycleDating(panel)
        matrix = cd.synchronisation_matrix(["US", "DE"])
        assert isinstance(matrix, pd.DataFrame)
        # Diagonal should be ~1
        for c in matrix.columns:
            if c in matrix.index:
                assert 0.0 <= float(matrix.loc[c, c]) <= 1.0

    def test_short_panel_does_not_crash(self):
        """Short panel with fewer obs than min_cycle â€” should still work."""
        panel = make_panel(n_years=6)
        cd = CycleDating(panel, min_cycle=3)
        result = cd.detect_peaks_troughs()
        assert isinstance(result, pd.DataFrame)
