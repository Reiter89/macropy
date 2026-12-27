"""Tests for CycleSuggestionEngine (R-06, R-07) — run, run_one, to_dataframe, predict_cycle."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.suggestion.cycle_suggestion_engine import (
    CycleSuggestionEngine,
    allocation_phase,
)
from macropy.analysis.suggestion.suggestion_result import SuggestionOutput

# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------


def make_engine_panel(
    n_countries: int = 4,
    n_years: int = 25,
    seed: int = 5,
) -> pd.DataFrame:
    """Minimal enriched panel for the suggestion engine (no BIS data required)."""
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP"][:n_countries]
    years = list(range(1999, 1999 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
            "NGDP_RPCH_z": rng.standard_normal(size),
            "PCPIPCH": rng.standard_normal(size) + 2.0,
            "PCPIPCH_z": rng.standard_normal(size),
            "LUR": rng.standard_normal(size) * 0.5 + 6.0,
            "fci": rng.standard_normal(size) * 0.1,
        },
        index=idx,
    )
    return df


def make_forecast_panel(
    countries: list[str],
    last_actual_year: int,
    horizon: int = 2,
    seed: int = 77,
) -> pd.DataFrame:
    """Synthetic VAR-like forecast panel with CI columns."""
    rng = np.random.default_rng(seed)
    forecast_years = list(range(last_actual_year + 1, last_actual_year + 1 + horizon))
    idx = pd.MultiIndex.from_product(
        [countries, forecast_years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    rows: dict = {}
    for col in ("NGDP_RPCH", "PCPIPCH", "LUR"):
        pt = rng.standard_normal(size) * 2 + 2.0
        sigma = np.abs(rng.standard_normal(size)) + 0.5
        rows[col] = pt
        rows[f"{col}_lower"] = pt - 1.96 * sigma
        rows[f"{col}_upper"] = pt + 1.96 * sigma
    return pd.DataFrame(rows, index=idx)


# ===========================================================================
# CycleSuggestionEngine — construction
# ===========================================================================


class TestCycleSuggestionEngineConstruction:
    def test_default_construction(self):
        engine = CycleSuggestionEngine(compute_fci=False)
        assert engine is not None

    def test_custom_fci_method(self):
        engine = CycleSuggestionEngine(compute_fci=True, fci_method="pca")
        assert engine._fci_method == "pca"

    def test_areas_and_years_filter_stored(self):
        engine = CycleSuggestionEngine(areas=["US"], years=[2020], compute_fci=False)
        assert engine._areas == ["US"]
        assert engine._years == [2020]


# ===========================================================================
# CycleSuggestionEngine.run()
# ===========================================================================


class TestCycleSuggestionEngineRun:
    @pytest.fixture(scope="class")
    def engine(self) -> CycleSuggestionEngine:
        return CycleSuggestionEngine(compute_fci=False)

    @pytest.fixture(scope="class")
    def panel(self) -> pd.DataFrame:
        return make_engine_panel()

    def test_returns_list(self, engine, panel):
        results = engine.run(panel)
        assert isinstance(results, list)

    def test_each_item_is_suggestion_output(self, engine, panel):
        results = engine.run(panel)
        assert all(isinstance(r, SuggestionOutput) for r in results)

    def test_result_count_matches_panel(self, engine, panel):
        results = engine.run(panel)
        expected = len(panel.index.droplevel(0).unique()) * len(
            panel.index.droplevel(1).unique()
        )
        assert len(results) == expected

    def test_areas_filter(self, panel):
        engine = CycleSuggestionEngine(compute_fci=False, areas=["US"])
        results = engine.run(panel)
        assert all(r.ref_area == "US" for r in results)

    def test_years_filter(self, panel):
        engine = CycleSuggestionEngine(compute_fci=False, years=[2000, 2001])
        results = engine.run(panel)
        assert all(r.time_period in (2000, 2001) for r in results)

    def test_cycle_position_economic_phase_is_string(self, engine, panel):
        results = engine.run(panel)
        for r in results:
            assert isinstance(r.cycle_position.economic_phase, str)

    def test_confidence_in_zero_one(self, engine, panel):
        results = engine.run(panel)
        for r in results:
            assert 0.0 <= r.cycle_position.confidence <= 1.0

    def test_run_with_phase_probs_returns_uncertainty(self, engine, panel):
        """When phase_probs_panel is passed, allocation_uncertainty should be set."""
        # Build a minimal phase_probs_panel aligned with one (country, year).
        idx = pd.MultiIndex.from_tuples(
            [("US", 1999)], names=["REF_AREA", "TIME_PERIOD"]
        )
        pp = pd.DataFrame(
            {
                "phase_label": ["expansion"],
                "phase_prob": [0.6],
                "expansion_prob": [0.6],
                "overheating_prob": [0.1],
                "stagflation_prob": [0.0],
                "recession_prob": [0.2],
                "recovery_prob": [0.1],
            },
            index=idx,
        )
        results = engine.run(panel, phase_probs_panel=pp)
        us_results = [
            r for r in results if r.ref_area == "US" and r.time_period == 1999
        ]
        assert len(us_results) == 1
        assert us_results[0].allocation_uncertainty is not None


# ===========================================================================
# CycleSuggestionEngine.run_one()
# ===========================================================================


class TestCycleSuggestionEngineRunOne:
    @pytest.fixture(scope="class")
    def engine(self):
        return CycleSuggestionEngine(compute_fci=False)

    @pytest.fixture(scope="class")
    def panel(self):
        return make_engine_panel()

    def test_returns_suggestion_output(self, engine, panel):
        result = engine.run_one(panel, "US", 1999)
        assert isinstance(result, SuggestionOutput)

    def test_ref_area_matches(self, engine, panel):
        result = engine.run_one(panel, "DE", 2000)
        assert result.ref_area == "DE"

    def test_time_period_matches(self, engine, panel):
        result = engine.run_one(panel, "US", 2001)
        assert result.time_period == 2001

    def test_with_phase_probs_row(self, engine, panel):
        pp_row = pd.Series(
            {
                "phase_label": "expansion",
                "phase_prob": 0.7,
                "expansion_prob": 0.7,
                "overheating_prob": 0.1,
                "stagflation_prob": 0.0,
                "recession_prob": 0.1,
                "recovery_prob": 0.1,
            }
        )
        result = engine.run_one(panel, "US", 1999, phase_probs_row=pp_row)
        assert result.allocation_uncertainty is not None


# ===========================================================================
# CycleSuggestionEngine.to_dataframe()
# ===========================================================================


class TestCycleSuggestionEngineToDataframe:
    @pytest.fixture(scope="class")
    def engine(self):
        return CycleSuggestionEngine(compute_fci=False)

    @pytest.fixture(scope="class")
    def panel(self):
        return make_engine_panel(n_countries=2, n_years=5)

    @pytest.fixture(scope="class")
    def results(self, engine, panel) -> list[SuggestionOutput]:
        return engine.run(panel)

    def test_returns_dataframe(self, engine, results):
        df = engine.to_dataframe(results)
        assert isinstance(df, pd.DataFrame)

    def test_index_has_two_levels(self, engine, results):
        df = engine.to_dataframe(results)
        assert isinstance(df.index, pd.MultiIndex)

    def test_has_economic_phase_column(self, engine, results):
        df = engine.to_dataframe(results)
        assert "economic_phase" in df.columns

    def test_has_fci_column(self, engine, results):
        df = engine.to_dataframe(results)
        assert "fci" in df.columns

    def test_row_count_matches_results(self, engine, results):
        df = engine.to_dataframe(results)
        assert len(df) == len(results)

    def test_empty_list_returns_empty_dataframe(self, engine):
        df = engine.to_dataframe([])
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


# ===========================================================================
# CycleSuggestionEngine.predict_cycle() — mocked VARForecast
# ===========================================================================


class TestPredictCycle:
    """Tests for predict_cycle() with VARForecast mocked out."""

    @pytest.fixture(scope="class")
    def actuals(self) -> pd.DataFrame:
        return make_engine_panel(n_countries=3, n_years=20)

    @pytest.fixture(scope="class")
    def forecast_panel(self, actuals) -> pd.DataFrame:
        countries = list(actuals.index.get_level_values(0).unique())
        last_year = int(actuals.index.get_level_values(1).max())
        return make_forecast_panel(countries, last_year, horizon=2)

    def _mock_var(self, forecast_panel: pd.DataFrame):
        """Context manager: patches VARForecast so fit_predict() returns forecast_panel."""
        mock_cls = MagicMock()
        mock_instance = MagicMock()
        mock_instance.fit_predict.return_value = forecast_panel
        mock_cls.return_value = mock_instance
        return patch(
            "macropy.analysis.modelling.forecasting.var.VARForecast",
            mock_cls,
        )

    def test_returns_dataframe(self, actuals, forecast_panel):
        engine = CycleSuggestionEngine(compute_fci=False)
        with self._mock_var(forecast_panel):
            result = engine.predict_cycle(
                actuals, method="var", horizon=2, n_mc_samples=5, seed=0
            )
        assert isinstance(result, pd.DataFrame)

    def test_index_is_multiindex(self, actuals, forecast_panel):
        engine = CycleSuggestionEngine(compute_fci=False)
        with self._mock_var(forecast_panel):
            result = engine.predict_cycle(actuals, horizon=2, n_mc_samples=5, seed=0)
        if not result.empty:
            assert isinstance(result.index, pd.MultiIndex)

    def test_has_expected_columns(self, actuals, forecast_panel):
        engine = CycleSuggestionEngine(compute_fci=False)
        with self._mock_var(forecast_panel):
            result = engine.predict_cycle(actuals, horizon=2, n_mc_samples=5, seed=0)
        for col in ("phase_label", "recession_prob", "confidence"):
            assert col in result.columns

    def test_countries_filter(self, actuals, forecast_panel):
        engine = CycleSuggestionEngine(compute_fci=False)
        sub_fc = forecast_panel.loc[
            forecast_panel.index.get_level_values(0).isin(["US", "DE"])
        ]
        with self._mock_var(sub_fc):
            result = engine.predict_cycle(
                actuals, countries=["US", "DE"], horizon=2, n_mc_samples=5, seed=0
            )
        if not result.empty:
            areas = set(result.index.get_level_values(0))
            assert areas.issubset({"US", "DE"})

    def test_invalid_method_raises(self, actuals):
        engine = CycleSuggestionEngine(compute_fci=False)
        with pytest.raises(ValueError, match="method must be"):
            engine.predict_cycle(actuals, method="arima")

    def test_forecast_years_only_in_output(self, actuals, forecast_panel):
        engine = CycleSuggestionEngine(compute_fci=False)
        with self._mock_var(forecast_panel):
            result = engine.predict_cycle(actuals, horizon=2, n_mc_samples=5, seed=0)
        if not result.empty:
            last_actual = int(actuals.index.get_level_values(1).max())
            assert all(y > last_actual for y in result.index.get_level_values(1))

    def test_forecast_output_includes_allocation_phase_and_sector_tilts(
        self, actuals, forecast_panel
    ):
        engine = CycleSuggestionEngine(compute_fci=False)
        with self._mock_var(forecast_panel):
            result = engine.predict_cycle(actuals, horizon=1, n_mc_samples=5, seed=0)
        assert "allocation_phase" in result.columns
        assert "sector_HEALTH_CARE" in result.columns
        assert "region_north_america" in result.columns


def test_forecast_phase_maps_to_sector_cycle_phase():
    assert allocation_phase("overheating") == "expansion"
    assert allocation_phase("stagflation") == "slowdown"
    assert allocation_phase("recession") == "contraction"


def test_country_sector_suggestions_return_every_sector():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples([("US", 2026)], names=["REF_AREA", "TIME_PERIOD"])
    forecast = pd.DataFrame(
        {
            "phase_label": ["recession"],
            "allocation_phase": ["contraction"],
            "phase_prob": [0.65],
            "confidence": [0.8],
            "allocation_uncertainty": [0.2],
            "region_north_america": [-0.6],
            "sector_HEALTH_CARE": [1.2],
            "sector_FINANCIALS": [-1.0],
            "notes": [("Credit gap is negative.",)],
        },
        index=idx,
    )
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    result = engine.predict_country_sector_suggestions(pd.DataFrame())

    assert len(result) == 2
    assert result.loc[("US", 2026, "HEALTH_CARE"), "suggestion"] == "overweight"
    assert result.loc[("US", 2026, "FINANCIALS"), "suggestion"] == "underweight"
    assert result.loc[("US", 2026, "HEALTH_CARE"), "suggestion_confidence_pct"] < 65.0


def test_region_suggestions_use_nominal_gdp_weights():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples(
        [("US", 2026), ("CA", 2026)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast = pd.DataFrame(
        {
            "expansion_prob": [0.8, 0.2],
            "overheating_prob": [0.0, 0.0],
            "stagflation_prob": [0.0, 0.0],
            "recession_prob": [0.2, 0.8],
            "recovery_prob": [0.0, 0.0],
            "confidence": [0.8, 0.8],
            "allocation_uncertainty": [0.1, 0.1],
            "region_north_america": [0.6, -0.6],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025), ("CA", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [20.0, 1.0]}, index=panel_idx)
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    result = engine.predict_region_suggestions(panel, regions=["north_america"])

    row = result.loc[("north_america", 2026)]
    assert row["weighting_method"] == "nominal_gdp"
    assert row["phase_label"] == "expansion"
    assert row["regional_tilt"] > 0.4


def test_region_sector_suggestions_explain_conflicting_views():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples(
        [("US", 2026), ("CA", 2026)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast = pd.DataFrame(
        {
            "expansion_prob": [0.8, 0.7],
            "overheating_prob": [0.0, 0.0],
            "stagflation_prob": [0.0, 0.0],
            "recession_prob": [0.2, 0.3],
            "recovery_prob": [0.0, 0.0],
            "confidence": [0.8, 0.8],
            "allocation_uncertainty": [0.1, 0.1],
            "region_north_america": [1.0, 1.0],
            "sector_HEALTH_CARE": [-1.0, -1.0],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025), ("CA", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [20.0, 1.0]}, index=panel_idx)
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    result = engine.predict_region_sector_suggestions(panel, regions=["north_america"])

    row = result.loc[("north_america", 2026, "HEALTH_CARE")]
    assert row["combined_view"] == "mixed"
    assert "Regional and sector tilts conflict." in row["confidence_reasons"]


def test_etf_report_uses_one_forecast_for_all_views():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples(
        [("US", 2026), ("CA", 2026)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast = pd.DataFrame(
        {
            "phase_label": ["expansion", "expansion"],
            "allocation_phase": ["expansion", "expansion"],
            "phase_prob": [0.8, 0.7],
            "expansion_prob": [0.8, 0.7],
            "overheating_prob": [0.0, 0.0],
            "stagflation_prob": [0.0, 0.0],
            "recession_prob": [0.2, 0.3],
            "recovery_prob": [0.0, 0.0],
            "confidence": [0.8, 0.8],
            "allocation_uncertainty": [0.1, 0.1],
            "region_north_america": [0.8, 0.6],
            "sector_HEALTH_CARE": [0.5, 0.4],
            "notes": [(), ()],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025), ("CA", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [20.0, 1.0]}, index=panel_idx)
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    report = engine.predict_etf_suggestions(
        panel, countries=["US"], regions=["north_america"]
    )

    assert len(report.country_sectors) == 2
    assert len(report.regions) == 1
    assert len(report.region_sectors) == 1
    assert len(report.ranked_regions()) == 1
    engine.predict_cycle.assert_called_once()


def test_sector_suggestions_aggregate_country_tilts():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples(
        [("US", 2026), ("CA", 2026)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast = pd.DataFrame(
        {
            "expansion_prob": [0.8, 0.2],
            "overheating_prob": [0.0, 0.0],
            "stagflation_prob": [0.0, 0.0],
            "recession_prob": [0.2, 0.8],
            "recovery_prob": [0.0, 0.0],
            "confidence": [0.8, 0.8],
            "sector_HEALTH_CARE": [1.0, -1.0],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025), ("CA", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [20.0, 1.0]}, index=panel_idx)
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    result = engine.predict_sector_suggestions(panel, countries=["US", "CA"])

    row = result.loc[(2026, "HEALTH_CARE")]
    assert row["suggestion"] == "overweight"
    assert row["weighting_method"] == "nominal_gdp"
    assert "Countries have conflicting sector tilts." in row["confidence_reasons"]


def test_macro_allocation_report_contains_all_axes():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples(
        [("US", 2026), ("CA", 2026)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast = pd.DataFrame(
        {
            "phase_label": ["expansion", "expansion"],
            "allocation_phase": ["expansion", "expansion"],
            "phase_prob": [0.8, 0.7],
            "expansion_prob": [0.8, 0.7],
            "overheating_prob": [0.0, 0.0],
            "stagflation_prob": [0.0, 0.0],
            "recession_prob": [0.2, 0.3],
            "recovery_prob": [0.0, 0.0],
            "confidence": [0.8, 0.8],
            "allocation_uncertainty": [0.1, 0.1],
            "region_north_america": [0.8, 0.6],
            "sector_HEALTH_CARE": [0.5, 0.4],
            "notes": [(), ()],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025), ("CA", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [20.0, 1.0]}, index=panel_idx)
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    report = engine.predict_macro_allocation(panel, regions=["north_america"])

    assert len(report.forecast) == 2
    assert len(report.readiness) == 2
    assert len(report.country_sectors) == 2
    assert len(report.sectors) == 1
    assert len(report.regions) == 1
    assert len(report.region_sectors) == 1
    assert len(report.ranked_sectors()) == 1
    country = report.country_sectors.loc[("US", 2026, "HEALTH_CARE")]
    region = report.regions.loc[("north_america", 2026)]
    combined = report.region_sectors.loc[("north_america", 2026, "HEALTH_CARE")]
    assert country["upside_phase"] == "expansion"
    assert country["downside_phase"] == "recession"
    assert country["downside_probability_pct"] == 20.0
    assert "recession probability overtakes" in country["invalidation_trigger"]
    assert country["allocation_instruction"] == "increase_allocation"
    assert country["position_strength"] in {"small", "moderate", "strong"}
    assert region["alternative_phase"] == "recession"
    assert region["allocation_instruction"] == "increase_allocation"
    assert combined["invalidation_trigger"] == region["invalidation_trigger"]
    assert combined["allocation_instruction"] == "increase_allocation"
    engine.predict_cycle.assert_called_once()


def test_macro_allocation_report_exposes_forecast_readiness():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples([("US", 2026)], names=["REF_AREA", "TIME_PERIOD"])
    forecast = pd.DataFrame(
        {
            "phase_label": ["expansion"],
            "allocation_phase": ["expansion"],
            "phase_prob": [0.8],
            "expansion_prob": [0.8],
            "overheating_prob": [0.0],
            "stagflation_prob": [0.0],
            "recession_prob": [0.2],
            "recovery_prob": [0.0],
            "confidence": [0.8],
            "allocation_uncertainty": [0.1],
            "region_north_america": [0.8],
            "sector_HEALTH_CARE": [0.5],
            "notes": [()],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", year) for year in range(2010, 2025)],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"NGDP_RPCH": range(15)}, index=panel_idx)
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    report = engine.predict_macro_allocation(
        panel, countries=["US"], regions=["north_america"]
    )

    readiness = report.readiness.loc["US"]
    assert readiness["forecast_available"]
    assert not readiness["is_ready"]
    assert "PCPIPCH" in readiness["missing_indicators"]


def test_macro_allocation_quality_report_reduces_confidence_with_reasons():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples(
        [("US", 2026), ("CA", 2026)], names=["REF_AREA", "TIME_PERIOD"]
    )
    forecast = pd.DataFrame(
        {
            "phase_label": ["expansion", "expansion"],
            "allocation_phase": ["expansion", "expansion"],
            "phase_prob": [0.8, 0.8],
            "expansion_prob": [0.8, 0.8],
            "overheating_prob": [0.0, 0.0],
            "stagflation_prob": [0.0, 0.0],
            "recession_prob": [0.2, 0.2],
            "recovery_prob": [0.0, 0.0],
            "confidence": [0.8, 0.8],
            "allocation_uncertainty": [0.1, 0.1],
            "region_north_america": [0.8, 0.8],
            "sector_HEALTH_CARE": [0.5, 0.5],
            "notes": [(), ()],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025), ("CA", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [1.0, 1.0]}, index=panel_idx)
    quality_report = SimpleNamespace(
        countries=pd.DataFrame(
            [
                {
                    "REF_AREA": "US",
                    "is_ready": False,
                    "failed_concepts": ("CREDIT_GAP",),
                    "missing_concepts": ("LUR",),
                }
            ]
        )
    )
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    report = engine.predict_macro_allocation(
        panel,
        regions=["north_america"],
        quality_report=quality_report,
    )

    us = report.country_sectors.loc[("US", 2026, "HEALTH_CARE")]
    ca = report.country_sectors.loc[("CA", 2026, "HEALTH_CARE")]
    region = report.regions.loc[("north_america", 2026)]
    assert us["suggestion_confidence_pct"] < ca["suggestion_confidence_pct"]
    assert "Data-quality contract is not fully met." in us["confidence_reasons"]
    assert region["data_confidence_pct"] < 100.0


def test_macro_allocation_uses_historical_overconfidence_to_reduce_confidence():
    engine = CycleSuggestionEngine(compute_fci=False)
    idx = pd.MultiIndex.from_tuples([("US", 2026)], names=["REF_AREA", "TIME_PERIOD"])
    forecast = pd.DataFrame(
        {
            "phase_label": ["expansion"],
            "allocation_phase": ["expansion"],
            "phase_prob": [0.8],
            "expansion_prob": [0.8],
            "overheating_prob": [0.0],
            "stagflation_prob": [0.0],
            "recession_prob": [0.2],
            "recovery_prob": [0.0],
            "confidence": [0.8],
            "allocation_uncertainty": [0.1],
            "region_north_america": [0.8],
            "sector_HEALTH_CARE": [0.5],
            "notes": [()],
        },
        index=idx,
    )
    panel_idx = pd.MultiIndex.from_tuples(
        [("US", 2025)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"NGDPD": [1.0]}, index=panel_idx)
    backtest_result = SimpleNamespace(
        by_country_horizon=pd.DataFrame(
            [
                {
                    "REF_AREA": "US",
                    "years_ahead": 1,
                    "phase_accuracy": 0.5,
                    "mean_predicted_confidence": 0.8,
                    "n_obs": 10,
                }
            ]
        )
    )
    engine.predict_cycle = MagicMock(return_value=forecast)  # type: ignore[method-assign]

    report = engine.predict_macro_allocation(
        panel,
        regions=["north_america"],
        backtest_result=backtest_result,
    )

    country = report.country_sectors.loc[("US", 2026, "HEALTH_CARE")]
    region = report.regions.loc[("north_america", 2026)]
    assert country["historical_confidence_pct"] == 62.5
    assert country["suggestion_confidence_pct"] < 80.0
    assert region["historical_confidence_pct"] == 62.5
    assert any(
        "adjusted downward" in reason for reason in country["confidence_reasons"]
    )
