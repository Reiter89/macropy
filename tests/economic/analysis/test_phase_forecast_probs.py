"""Tests for PhaseForecast.classify() and PhaseForecast.classify_probs() (R-05)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.economic.phase_forecast import PhaseForecast
from macropy.analysis.economic.regime import RegimeDetector

# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------


def make_actuals(
    n_countries: int = 4,
    n_years: int = 30,
    seed: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = [f"C{i}" for i in range(n_countries)]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.0,
            "PCPIPCH": rng.standard_normal(size) * 1 + 2.0,
            "LUR": rng.standard_normal(size) * 0.5 + 6.0,
        },
        index=idx,
    )
    return df


def make_var_forecast(
    actuals: pd.DataFrame,
    horizon: int = 3,
    seed: int = 99,
) -> pd.DataFrame:
    """Synthetic VAR-like forecast panel with point-forecast + CI columns."""
    rng = np.random.default_rng(seed)
    countries = list(actuals.index.get_level_values(0).unique())
    last_year = int(actuals.index.get_level_values(1).max())
    forecast_years = list(range(last_year + 1, last_year + 1 + horizon))
    idx = pd.MultiIndex.from_product(
        [countries, forecast_years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    rows: dict = {}
    for col in ("NGDP_RPCH", "PCPIPCH", "LUR"):
        point = rng.standard_normal(size) * 2 + 2.0
        sigma = np.abs(rng.standard_normal(size)) * 0.5 + 0.5
        rows[col] = point
        rows[f"{col}_lower"] = point - 1.96 * sigma
        rows[f"{col}_upper"] = point + 1.96 * sigma
    return pd.DataFrame(rows, index=idx)


# ---------------------------------------------------------------------------
# Imports under test
# ---------------------------------------------------------------------------

# ===========================================================================
# PhaseForecast — construction validation
# ===========================================================================


class TestPhaseForecastConstruction:
    def test_rejects_flat_actuals(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0]})
        forecast = make_var_forecast(make_actuals())
        rd = RegimeDetector(make_actuals())
        with pytest.raises(ValueError, match="MultiIndex"):
            PhaseForecast(flat, forecast, rd)

    def test_rejects_flat_forecast(self):
        actuals = make_actuals()
        flat = pd.DataFrame({"NGDP_RPCH": [1.0]})
        rd = RegimeDetector(actuals)
        with pytest.raises(ValueError, match="MultiIndex"):
            PhaseForecast(actuals, flat, rd)


# ===========================================================================
# PhaseForecast.classify()
# ===========================================================================


class TestPhaseForecastClassify:
    @pytest.fixture(scope="class")
    def pf(self) -> PhaseForecast:
        actuals = make_actuals()
        forecast = make_var_forecast(actuals)
        rd = RegimeDetector(actuals)
        return PhaseForecast(actuals, forecast, rd)

    def test_returns_dataframe(self, pf):
        result = pf.classify()
        assert isinstance(result, pd.DataFrame)

    def test_has_phase_label_column(self, pf):
        result = pf.classify()
        assert "phase_label" in result.columns

    def test_has_phase_prob_column(self, pf):
        result = pf.classify()
        assert "phase_prob" in result.columns

    def test_index_is_multiindex(self, pf):
        result = pf.classify()
        assert isinstance(result.index, pd.MultiIndex)

    def test_forecast_years_only(self, pf):
        actuals = make_actuals()
        forecast = make_var_forecast(actuals, horizon=3)
        rd = RegimeDetector(actuals)
        result = PhaseForecast(actuals, forecast, rd).classify()
        last_actual_year = int(actuals.index.get_level_values(1).max())
        forecast_years = result.index.get_level_values(1)
        assert all(y > last_actual_year for y in forecast_years)

    def test_point_forecast_populated_after_classify(self, pf):
        pf.classify()
        assert pf.point_forecast is not None

    def test_labels_are_strings(self, pf):
        for label in pf.classify()["phase_label"]:
            assert isinstance(label, str)


# ===========================================================================
# PhaseForecast.classify_probs()
# ===========================================================================


class TestPhaseForecastClassifyProbs:
    @pytest.fixture(scope="class")
    def pf(self) -> PhaseForecast:
        actuals = make_actuals(n_countries=3, n_years=25)
        forecast = make_var_forecast(actuals, horizon=2)
        rd = RegimeDetector(actuals)
        return PhaseForecast(actuals, forecast, rd)

    def test_returns_dataframe(self, pf):
        result = pf.classify_probs(n_samples=10, seed=42)
        assert isinstance(result, pd.DataFrame)

    def test_has_phase_label_column(self, pf):
        result = pf.classify_probs(n_samples=10, seed=42)
        assert "phase_label" in result.columns

    def test_has_all_phase_prob_columns(self, pf):
        result = pf.classify_probs(n_samples=10, seed=42)
        for col in (
            "expansion_prob",
            "recession_prob",
            "overheating_prob",
            "stagflation_prob",
            "recovery_prob",
        ):
            assert col in result.columns

    def test_prob_columns_sum_to_one(self, pf):
        """Probabilities over all phases must sum to ~1 for each row."""
        result = pf.classify_probs(n_samples=20, seed=42)
        phase_cols = [
            "expansion_prob",
            "overheating_prob",
            "stagflation_prob",
            "recession_prob",
            "recovery_prob",
        ]
        # Include unknown_prob if present.
        if "unknown_prob" in result.columns:
            phase_cols.append("unknown_prob")
        row_sums = result[phase_cols].sum(axis=1)
        assert (row_sums - 1.0).abs().max() < 1e-9

    def test_probs_in_zero_one(self, pf):
        result = pf.classify_probs(n_samples=10, seed=42)
        for col in ("expansion_prob", "recession_prob"):
            assert (result[col] >= 0.0).all() and (result[col] <= 1.0).all()

    def test_seed_reproducibility(self, pf):
        r1 = pf.classify_probs(n_samples=10, seed=7)
        r2 = pf.classify_probs(n_samples=10, seed=7)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_may_differ(self, pf):
        r1 = pf.classify_probs(n_samples=50, seed=1)
        r2 = pf.classify_probs(n_samples=50, seed=2)
        # At least some row probabilities should differ.
        assert not r1["recession_prob"].equals(r2["recession_prob"])

    def test_point_forecast_set(self, pf):
        pf.classify_probs(n_samples=5, seed=0)
        assert pf.point_forecast is not None

    def test_index_is_multiindex(self, pf):
        result = pf.classify_probs(n_samples=5, seed=0)
        assert isinstance(result.index, pd.MultiIndex)

    def test_forecast_years_only_in_output(self, pf):
        actuals = make_actuals(n_countries=2, n_years=20)
        forecast = make_var_forecast(actuals, horizon=2)
        rd = RegimeDetector(actuals)
        result = PhaseForecast(actuals, forecast, rd).classify_probs(n_samples=5)
        last_actual = int(actuals.index.get_level_values(1).max())
        assert all(y > last_actual for y in result.index.get_level_values(1))


# ===========================================================================
# PhaseForecast — no-CI fallback (deterministic point forecast)
# ===========================================================================


class TestPhaseForecastNoCIs:
    def test_classify_probs_without_ci_columns(self):
        """When the forecast has no CI columns, classify_probs should still run."""
        actuals = make_actuals(n_countries=2, n_years=20)
        # Build a forecast WITHOUT lower/upper CI columns.
        countries = list(actuals.index.get_level_values(0).unique())
        last_year = int(actuals.index.get_level_values(1).max())
        idx = pd.MultiIndex.from_product(
            [countries, [last_year + 1]],
            names=["REF_AREA", "TIME_PERIOD"],
        )
        forecast_no_ci = pd.DataFrame(
            {
                "NGDP_RPCH": [2.0] * len(idx),
                "PCPIPCH": [2.0] * len(idx),
                "LUR": [6.0] * len(idx),
            },
            index=idx,
        )
        rd = RegimeDetector(actuals)
        pf = PhaseForecast(actuals, forecast_no_ci, rd)
        result = pf.classify_probs(n_samples=5, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert "phase_label" in result.columns
