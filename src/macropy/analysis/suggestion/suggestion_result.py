"""Result dataclasses for the macro-cycle suggestion engine.

All dataclasses are frozen (immutable) to prevent accidental in-place
mutation after the engine has produced its output.

Hierarchy
---------
``SuggestionOutput``
    Top-level container returned by :class:`CycleSuggestionEngine`.
    ├── ``CyclePosition``       – identified economic phase + confidence
    ├── ``CycleSignalSet``      – raw signal values that drove the output
    ├── ``AssetClassAllocation``– tilt scores for 7 asset classes
    ├── ``SectorRanking``       – tilt scores for 11 GICS L1 sectors
    ├── ``IndustryRanking``     – tilt scores for GICS L2 industry groups
    └── ``GeographicAllocation``– regional tilt scores

Tilt convention
---------------
All ``tilt`` fields use the scale: −2 (strong underweight) → 0 (neutral)
→ +2 (strong overweight).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Phase taxonomy
# ---------------------------------------------------------------------------


class EconomicPhase:
    """String constants for the four canonical Economic Clock phases."""

    EXPANSION = "expansion"  # above-trend growth, rising inflation
    SLOWDOWN = "slowdown"  # slowing growth, still above-trend
    CONTRACTION = "contraction"  # below-trend growth, falling inflation
    RECOVERY = "recovery"  # below-trend growth, re-accelerating


class RateEnvironment:
    """String constants describing the prevailing rate environment."""

    TIGHTENING = "tightening"
    NEUTRAL = "neutral"
    EASING = "easing"


class FinancialCyclePhase:
    """String constants for the financial/credit cycle phase."""

    EXPANSION = "expansion"  # credit growing, FCI loose
    PEAK = "peak"  # credit growth decelerating, FCI tightening
    CONTRACTION = "contraction"  # credit contracting, FCI tight
    TROUGH = "trough"  # credit stabilising, FCI loosening


# ---------------------------------------------------------------------------
# Cycle position
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CyclePosition:
    """Identified economic and financial cycle position for one (country, year).

    Attributes
    ----------
    economic_phase:
        One of :class:`EconomicPhase` constants.
    financial_phase:
        One of :class:`FinancialCyclePhase` constants.
    rate_environment:
        One of :class:`RateEnvironment` constants.
    confidence:
        Signal agreement score in [0, 1]. Higher values indicate that more
        underlying indicators agree with the identified phase.
    growth_zscore:
        Z-score of real GDP growth relative to the country's own history.
    inflation_zscore:
        Z-score of CPI inflation relative to the country's own history.
    """

    economic_phase: str
    financial_phase: str
    rate_environment: str
    confidence: float
    growth_zscore: float
    inflation_zscore: float


# ---------------------------------------------------------------------------
# Signal set
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CycleSignalSet:
    """Underlying macro signals that drove the cycle identification.

    All numeric values are floats or ``None`` when the data are unavailable.
    Categorical values are strings (e.g., ``"tightening"``).
    """

    # -- Economic cycle signals --
    gdp_growth: Optional[float]  # NGDP_RPCH  or NGDPD_RPCH, % yoy
    gdp_growth_z: Optional[float]  # z-score vs own history
    gdp_growth_hp_cycle: Optional[float]  # HP-cycle component (growth gap)
    inflation: Optional[float]  # PCPIPCH, % yoy
    inflation_z: Optional[float]  # z-score
    unemployment: Optional[float]  # LUR
    output_gap: Optional[float]  # NGAP, % of potential GDP

    # -- Monetary / yield signals --
    policy_rate: Optional[float]  # CB_POLICY_RATE (BIS)
    rate_direction: Optional[str]  # "tightening" | "neutral" | "easing"
    yield_curve_slope: Optional[float]  # GOV_BOND_YIELD_LT − CB_POLICY_RATE
    real_yield_lt: Optional[float]  # GOV_BOND_YIELD_LT − PCPIPCH
    real_short_rate: Optional[float]  # MONEY_MARKET_RATE − PCPIPCH

    # -- Financial / credit signals --
    credit_gap: Optional[float]  # CREDIT_GAP (BIS)
    debt_service_ratio: Optional[float]  # DEBT_SERVICE_RATIO (BIS)
    fci: Optional[float]  # Synthetic FCI (positive = tight)
    fci_uncertainty: Optional[float]  # Kalman-smoother state-variance √ (DFM only)
    financial_phase: Optional[str]  # FinancialCyclePhase constant

    # -- External / commodity signals --
    reer_hp_cycle: Optional[float]  # REER_hp_cycle
    house_price_hp_cycle: Optional[float]  # HOUSE_PRICE_REAL_hp_cycle
    terms_of_trade_z: Optional[float]  # TTPCH z-score (proxy for commodity exp)

    # Global commodity trends (from IMF G001 group)
    energy_trend: Optional[str]  # "rising" | "falling" | "neutral"
    metals_trend: Optional[str]
    food_trend: Optional[str]

    # -- Coverage metadata --
    coverage_tier: int = 3  # OECD coverage tier (1=best, 3=fallback)
    ref_area: str = ""
    time_period: int = 0


# ---------------------------------------------------------------------------
# Output containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssetClassAllocation:
    """Macro-driven tilt scores for 7 broad asset classes.

    Scale: −2 (strong UW) to +2 (strong OW); 0 = benchmark neutral.
    """

    gov_bonds_long: float = 0.0  # long-duration government bonds
    gov_bonds_short: float = 0.0  # short-duration / front-end rates
    equities_broad: float = 0.0  # global equities (broad index)
    commodities: float = 0.0  # broad commodity basket
    real_estate: float = 0.0  # listed / physical real estate
    cash: float = 0.0  # cash / money market
    fx_usd: float = 0.0  # USD vs. rest-of-world tilt (+ve = OW USD)

    def as_dict(self) -> Dict[str, float]:
        return {
            "gov_bonds_long": self.gov_bonds_long,
            "gov_bonds_short": self.gov_bonds_short,
            "equities_broad": self.equities_broad,
            "commodities": self.commodities,
            "real_estate": self.real_estate,
            "cash": self.cash,
            "fx_usd": self.fx_usd,
        }


@dataclass(frozen=True)
class SectorRanking:
    """Macro-driven tilt scores for 11 GICS Level-1 sectors.

    Scale: −2 (strong UW) to +2 (strong OW); 0 = neutral.
    """

    COMMUNICATION_SERVICES: float = 0.0
    CONSUMER_DISCRETIONARY: float = 0.0
    CONSUMER_STAPLES: float = 0.0
    ENERGY: float = 0.0
    FINANCIALS: float = 0.0
    HEALTH_CARE: float = 0.0
    INDUSTRIALS: float = 0.0
    INFORMATION_TECHNOLOGY: float = 0.0
    MATERIALS: float = 0.0
    REAL_ESTATE: float = 0.0
    UTILITIES: float = 0.0

    def ranked(self) -> List[tuple]:
        """Return sectors sorted from most OW to most UW as (sector, tilt) tuples."""
        return sorted(
            [
                ("COMMUNICATION_SERVICES", self.COMMUNICATION_SERVICES),
                ("CONSUMER_DISCRETIONARY", self.CONSUMER_DISCRETIONARY),
                ("CONSUMER_STAPLES", self.CONSUMER_STAPLES),
                ("ENERGY", self.ENERGY),
                ("FINANCIALS", self.FINANCIALS),
                ("HEALTH_CARE", self.HEALTH_CARE),
                ("INDUSTRIALS", self.INDUSTRIALS),
                ("INFORMATION_TECHNOLOGY", self.INFORMATION_TECHNOLOGY),
                ("MATERIALS", self.MATERIALS),
                ("REAL_ESTATE", self.REAL_ESTATE),
                ("UTILITIES", self.UTILITIES),
            ],
            key=lambda x: x[1],
            reverse=True,
        )

    def as_dict(self) -> Dict[str, float]:
        return dict(self.ranked())


@dataclass(frozen=True)
class IndustryRanking:
    """Macro-driven tilt scores for selected GICS Level-2 industry groups.

    Only the most cycle-sensitive sub-industries are scored; others default
    to the parent sector tilt.  Scale: −2 to +2; 0 = neutral.
    """

    # ENERGY
    energy_equipment_services: float = 0.0
    oil_gas_consumable_fuels: float = 0.0

    # MATERIALS
    chemicals: float = 0.0
    metals_mining: float = 0.0
    construction_materials: float = 0.0

    # INDUSTRIALS
    capital_goods: float = 0.0
    transportation: float = 0.0
    commercial_prof_services: float = 0.0

    # CONSUMER_DISCRETIONARY
    automobiles_components: float = 0.0
    consumer_durables: float = 0.0
    retailing: float = 0.0

    # CONSUMER_STAPLES
    food_beverage_tobacco: float = 0.0
    household_products: float = 0.0

    # FINANCIALS
    banks: float = 0.0
    diversified_financials: float = 0.0
    insurance: float = 0.0
    real_estate_fin: float = 0.0  # GICS: Real Estate sub under Financials

    # INFORMATION_TECHNOLOGY
    software_services: float = 0.0
    tech_hardware: float = 0.0
    semiconductors: float = 0.0

    # HEALTH_CARE
    pharma_biotech: float = 0.0
    health_care_equipment: float = 0.0

    # UTILITIES
    electric_utilities: float = 0.0
    renewable_electricity: float = 0.0

    # COMMUNICATION_SERVICES
    media_entertainment: float = 0.0
    telecom_services: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        import dataclasses

        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def ranked(self) -> List[tuple]:
        return sorted(self.as_dict().items(), key=lambda x: x[1], reverse=True)


@dataclass(frozen=True)
class GeographicAllocation:
    """Macro-driven regional tilt scores.

    Scale: −2 (UW) to +2 (OW); 0 = benchmark.
    Regions use MSCI-style groupings.
    """

    north_america: float = 0.0
    europe_devel: float = 0.0  # Developed Europe (ex-EM)
    japan: float = 0.0
    asia_pacific_devel: float = 0.0  # Australia, NZ, HK, Singapore
    em_asia: float = 0.0  # China, Korea, Taiwan, India, ASEAN
    em_latam: float = 0.0
    em_emea: float = 0.0  # EM Eastern Europe / Middle East / Africa

    def as_dict(self) -> Dict[str, float]:
        return {
            "north_america": self.north_america,
            "europe_devel": self.europe_devel,
            "japan": self.japan,
            "asia_pacific_devel": self.asia_pacific_devel,
            "em_asia": self.em_asia,
            "em_latam": self.em_latam,
            "em_emea": self.em_emea,
        }


# ---------------------------------------------------------------------------
# Top-level output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuggestionOutput:
    """Complete output of one :class:`CycleSuggestionEngine` run.

    Attributes
    ----------
    ref_area:
        ISO-2 country code this output refers to.
    time_period:
        Year (integer) for which the suggestions apply.
    cycle_position:
        Identified cycle position (economic + financial phases).
    signals:
        Raw underlying macro signals.
    asset_class:
        Asset-class tilt scores.
    sectors:
        GICS L1 sector tilt scores.
    industries:
        GICS L2 industry tilt scores.
    geography:
        Regional allocation tilt scores.
    notes:
        List of human-readable justification strings (optional).
    """

    ref_area: str
    time_period: int
    cycle_position: CyclePosition
    signals: CycleSignalSet
    asset_class: AssetClassAllocation
    sectors: SectorRanking
    industries: IndustryRanking
    geography: GeographicAllocation
    notes: List[str] = field(default_factory=list)
    allocation_uncertainty: Optional[float] = None
    phase_prob_dist: Optional[Dict[str, float]] = None

    def summary(self) -> str:
        """One-line text summary suitable for logging or notebook display."""
        cp = self.cycle_position
        tier = self.signals.coverage_tier
        unc_str = (
            f", unc={self.allocation_uncertainty:.3f}"
            if self.allocation_uncertainty is not None
            else ""
        )
        return (
            f"{self.ref_area} {self.time_period}: "
            f"econ={cp.economic_phase}, fin={cp.financial_phase}, "
            f"rates={cp.rate_environment}, conf={cp.confidence:.2f} [T{tier}]{unc_str}"
        )


@dataclass(frozen=True)
class ETFSuggestionReport:
    """Consistent country, region, and region-sector ETF suggestion tables."""

    forecast: pd.DataFrame
    country_sectors: pd.DataFrame
    regions: pd.DataFrame
    region_sectors: pd.DataFrame

    def ranked_regions(self) -> pd.DataFrame:
        """Return regional ETF views ranked from strongest to weakest tilt."""
        return self.regions.sort_values("regional_tilt", ascending=False)

    def ranked_region_sectors(self) -> pd.DataFrame:
        """Return agreeing regional-sector views ranked by combined tilt."""
        views = self.region_sectors.loc[
            ~self.region_sectors["combined_view"].isin({"mixed", "neutral"})
        ]
        return views.sort_values("combined_tilt", ascending=False)


@dataclass(frozen=True)
class MacroAllocationReport:
    """Complete macro allocation output across geography and sector axes."""

    forecast: pd.DataFrame
    readiness: pd.DataFrame
    country_sectors: pd.DataFrame
    sectors: pd.DataFrame
    regions: pd.DataFrame
    region_sectors: pd.DataFrame

    def ranked_sectors(self) -> pd.DataFrame:
        """Return global/selected-universe sector views by macro tilt."""
        return self.sectors.sort_values("sector_tilt", ascending=False)

    def ranked_regions(self) -> pd.DataFrame:
        """Return regional views by macro tilt."""
        return self.regions.sort_values("regional_tilt", ascending=False)

    def ranked_country_sectors(self) -> pd.DataFrame:
        """Return country-sector views by sector tilt."""
        return self.country_sectors.sort_values("sector_tilt", ascending=False)

    def ranked_region_sectors(self) -> pd.DataFrame:
        """Return agreeing region-sector views by combined macro tilt."""
        views = self.region_sectors.loc[
            ~self.region_sectors["combined_view"].isin({"mixed", "neutral"})
        ]
        return views.sort_values("combined_tilt", ascending=False)
