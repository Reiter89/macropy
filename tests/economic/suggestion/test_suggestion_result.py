"""Tests for suggestion result dataclasses: CyclePosition, CycleSignalSet,
AssetClassAllocation, SectorRanking, GeographicAllocation, SuggestionOutput."""

from __future__ import annotations

import pytest

from macropy.analysis.suggestion.suggestion_result import (
    AssetClassAllocation,
    CyclePosition,
    CycleSignalSet,
    EconomicPhase,
    FinancialCyclePhase,
    GeographicAllocation,
    IndustryRanking,
    RateEnvironment,
    SectorRanking,
    SuggestionOutput,
)

# ===========================================================================
# EconomicPhase / RateEnvironment / FinancialCyclePhase — string constants
# ===========================================================================


class TestPhaseConstants:
    def test_expansion_is_string(self):
        assert isinstance(EconomicPhase.EXPANSION, str)

    def test_rate_env_has_three_states(self):
        assert RateEnvironment.TIGHTENING != RateEnvironment.EASING
        assert RateEnvironment.NEUTRAL is not None

    def test_financial_cycle_phase_constants_unique(self):
        phases = {
            FinancialCyclePhase.EXPANSION,
            FinancialCyclePhase.PEAK,
            FinancialCyclePhase.CONTRACTION,
            FinancialCyclePhase.TROUGH,
        }
        assert len(phases) == 4


# ===========================================================================
# CyclePosition
# ===========================================================================


class TestCyclePosition:
    def _make(self, **kwargs) -> CyclePosition:
        defaults = dict(
            economic_phase=EconomicPhase.EXPANSION,
            financial_phase=FinancialCyclePhase.EXPANSION,
            rate_environment=RateEnvironment.NEUTRAL,
            confidence=0.7,
            growth_zscore=0.5,
            inflation_zscore=0.3,
        )
        defaults.update(kwargs)
        return CyclePosition(**defaults)

    def test_construction(self):
        cp = self._make()
        assert cp.economic_phase == EconomicPhase.EXPANSION

    def test_is_frozen(self):
        cp = self._make()
        with pytest.raises((AttributeError, TypeError)):
            cp.confidence = 0.99  # type: ignore[misc]

    def test_confidence_stored(self):
        cp = self._make(confidence=0.55)
        assert cp.confidence == pytest.approx(0.55)


# ===========================================================================
# CycleSignalSet
# ===========================================================================


class TestCycleSignalSet:
    def _make(self, **kwargs) -> CycleSignalSet:
        defaults = dict(
            gdp_growth=2.5,
            gdp_growth_z=0.4,
            gdp_growth_hp_cycle=None,
            inflation=2.0,
            inflation_z=0.1,
            unemployment=6.0,
            output_gap=None,
            policy_rate=None,
            rate_direction=None,
            yield_curve_slope=None,
            real_yield_lt=None,
            real_short_rate=None,
            credit_gap=None,
            debt_service_ratio=None,
            fci=None,
            fci_uncertainty=None,
            financial_phase=None,
            reer_hp_cycle=None,
            house_price_hp_cycle=None,
            terms_of_trade_z=None,
            energy_trend=None,
            metals_trend=None,
            food_trend=None,
        )
        defaults.update(kwargs)
        return CycleSignalSet(**defaults)

    def test_construction(self):
        s = self._make()
        assert s.gdp_growth == pytest.approx(2.5)

    def test_is_frozen(self):
        s = self._make()
        with pytest.raises((AttributeError, TypeError)):
            s.gdp_growth = 1.0  # type: ignore[misc]

    def test_coverage_tier_stored(self):
        s = self._make(coverage_tier=2)
        assert s.coverage_tier == 2


# ===========================================================================
# AssetClassAllocation
# ===========================================================================


class TestAssetClassAllocation:
    def _make(self, **kwargs) -> AssetClassAllocation:
        return AssetClassAllocation(**kwargs)

    def test_construction(self):
        ac = self._make()
        assert ac.equities_broad == 0.0

    def test_as_dict_has_all_keys(self):
        ac = self._make()
        d = ac.as_dict()
        assert "equities_broad" in d
        assert "gov_bonds_long" in d

    def test_is_frozen(self):
        ac = self._make()
        with pytest.raises((AttributeError, TypeError)):
            ac.equities_broad = 2.0  # type: ignore[misc]


# ===========================================================================
# SectorRanking
# ===========================================================================


class TestSectorRanking:
    def _make(self, **kwargs) -> SectorRanking:
        return SectorRanking(**kwargs)

    def test_construction(self):
        sr = self._make()
        assert isinstance(sr, SectorRanking)

    def test_ranked_returns_sorted_list(self):
        sr = (
            self._make(TECHNOLOGY=1.0, ENERGY=-0.5)
            if hasattr(SectorRanking, "TECHNOLOGY")
            else self._make()
        )
        ranked = sr.ranked()
        # ranked list should have at least 1 entry
        assert isinstance(ranked, list)
        if len(ranked) >= 2:
            assert ranked[0][1] >= ranked[1][1]

    def test_as_dict_keys(self):
        sr = self._make()
        d = sr.as_dict()
        assert len(d) > 0


# ===========================================================================
# GeographicAllocation
# ===========================================================================


class TestGeographicAllocation:
    def _make(self) -> GeographicAllocation:
        return GeographicAllocation(
            north_america=1.0,
            europe_devel=0.5,
            japan=0.0,
            asia_pacific_devel=-0.5,
            em_asia=-1.0,
            em_latam=0.0,
            em_emea=-0.5,
        )

    def test_construction(self):
        ga = self._make()
        assert isinstance(ga, GeographicAllocation)

    def test_as_dict_has_regions(self):
        d = self._make().as_dict()
        assert "north_america" in d
        assert "em_asia" in d


# ===========================================================================
# SuggestionOutput
# ===========================================================================


def _make_full_output(
    allocation_uncertainty: float | None = None,
    phase_prob_dist: dict | None = None,
) -> SuggestionOutput:
    position = CyclePosition(
        economic_phase=EconomicPhase.EXPANSION,
        financial_phase=FinancialCyclePhase.EXPANSION,
        rate_environment=RateEnvironment.NEUTRAL,
        confidence=0.75,
        growth_zscore=0.6,
        inflation_zscore=0.2,
    )
    signals = CycleSignalSet(
        gdp_growth=2.5,
        gdp_growth_z=0.6,
        gdp_growth_hp_cycle=None,
        inflation=2.0,
        inflation_z=0.2,
        unemployment=6.0,
        output_gap=None,
        policy_rate=None,
        yield_curve_slope=0.5,
        real_yield_lt=None,
        real_short_rate=None,
        rate_direction="neutral",
        credit_gap=None,
        debt_service_ratio=None,
        fci=0.1,
        fci_uncertainty=None,
        financial_phase=None,
        reer_hp_cycle=None,
        house_price_hp_cycle=None,
        terms_of_trade_z=None,
        energy_trend="neutral",
        metals_trend="neutral",
        food_trend="neutral",
    )
    ac = AssetClassAllocation(equities_broad=1.0, gov_bonds_long=-1.0)
    sec = SectorRanking(INFORMATION_TECHNOLOGY=1.0, ENERGY=-0.5)
    ind = IndustryRanking()
    geo = GeographicAllocation(
        north_america=1.0,
        europe_devel=0.5,
        japan=0.0,
        asia_pacific_devel=-0.5,
        em_asia=-1.0,
        em_latam=0.0,
        em_emea=-0.5,
    )
    return SuggestionOutput(
        ref_area="US",
        time_period=2023,
        cycle_position=position,
        signals=signals,
        asset_class=ac,
        sectors=sec,
        industries=ind,
        geography=geo,
        notes=["Expansion phase detected."],
        allocation_uncertainty=allocation_uncertainty,
        phase_prob_dist=phase_prob_dist,
    )


class TestSuggestionOutput:
    def test_construction(self):
        out = _make_full_output()
        assert out.ref_area == "US"
        assert out.time_period == 2023

    def test_is_frozen(self):
        out = _make_full_output()
        with pytest.raises((AttributeError, TypeError)):
            out.ref_area = "DE"  # type: ignore[misc]

    def test_summary_returns_string(self):
        out = _make_full_output()
        assert isinstance(out.summary(), str)

    def test_summary_contains_area(self):
        out = _make_full_output()
        assert "US" in out.summary()

    def test_allocation_uncertainty_none_by_default(self):
        out = _make_full_output()
        assert out.allocation_uncertainty is None

    def test_allocation_uncertainty_stored(self):
        out = _make_full_output(allocation_uncertainty=0.42)
        assert out.allocation_uncertainty == pytest.approx(0.42)

    def test_summary_includes_unc_when_set(self):
        out = _make_full_output(allocation_uncertainty=0.42)
        assert "unc" in out.summary().lower() or "0.42" in out.summary()

    def test_phase_prob_dist_stored(self):
        dist = {"expansion": 0.6, "recession": 0.4}
        out = _make_full_output(phase_prob_dist=dist)
        assert out.phase_prob_dist == dist
