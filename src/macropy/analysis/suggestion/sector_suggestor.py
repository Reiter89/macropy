"""Sector and industry suggestion engines.

``SectorSuggestor``
    Produces ``SectorRanking`` from the cycle position, rate environment
    and commodity trends.  Uses :data:`SECTOR_CYCLE_MAP` (3-tuple key) with
    commodity overlay from :data:`COMMODITY_SECTOR_OVERLAY`.

``IndustrySuggestor``
    Produces ``IndustryRanking`` by taking the sector tilt scores and adding
    intra-sector relative tilts from :data:`INDUSTRY_CYCLE_MAP`.
"""

from __future__ import annotations

import logging
from typing import Dict

from macropy.analysis.suggestion.knowledge_base.industry_cycle_map import (
    INDUSTRY_CYCLE_MAP,
)
from macropy.analysis.suggestion.knowledge_base.sector_cycle_map import (
    COMMODITY_SECTOR_OVERLAY,
    SECTOR_CYCLE_MAP,
)
from macropy.analysis.suggestion.suggestion_result import (
    CyclePosition,
    CycleSignalSet,
    IndustryRanking,
    SectorRanking,
)

logger = logging.getLogger(__name__)

_TILT_MIN: float = -2.0
_TILT_MAX: float = +2.0

_ALL_SECTORS = [
    "COMMUNICATION_SERVICES",
    "CONSUMER_DISCRETIONARY",
    "CONSUMER_STAPLES",
    "ENERGY",
    "FINANCIALS",
    "HEALTH_CARE",
    "INDUSTRIALS",
    "INFORMATION_TECHNOLOGY",
    "MATERIALS",
    "REAL_ESTATE",
    "UTILITIES",
]


def _cap(v: float) -> float:
    return max(_TILT_MIN, min(_TILT_MAX, v))


def _confidence_scale(confidence: float) -> float:
    return 0.25 + 0.75 * confidence


def _classify_commodity_regime(signals: CycleSignalSet) -> str:
    """Derive a combined commodity regime: 'boom', 'bust', or 'neutral'."""
    trends = [signals.energy_trend, signals.metals_trend, signals.food_trend]
    rising = sum(1 for t in trends if t == "rising")
    falling = sum(1 for t in trends if t == "falling")
    if rising >= 2:
        return "boom"
    if falling >= 2:
        return "bust"
    return "neutral"


def _lookup_sector_tilts(econ: str, rate: str, commodity: str) -> Dict[str, float]:
    """Look up sector tilts with fall-back chain."""
    key = (econ, rate, commodity)
    if key in SECTOR_CYCLE_MAP:
        return dict(SECTOR_CYCLE_MAP[key])

    key2 = (econ, rate, "neutral")
    if key2 in SECTOR_CYCLE_MAP:
        logger.debug("SectorSuggestor: fell back to key %s", key2)
        return dict(SECTOR_CYCLE_MAP[key2])

    key3 = (econ, "neutral", "neutral")
    if key3 in SECTOR_CYCLE_MAP:
        logger.debug("SectorSuggestor: fell back to key %s", key3)
        return dict(SECTOR_CYCLE_MAP[key3])

    logger.debug("SectorSuggestor: no match for %s — returning zeros", key)
    return {s: 0.0 for s in _ALL_SECTORS}


class SectorSuggestor:
    """Produce ``SectorRanking`` from cycle position and commodity signals."""

    def suggest(
        self,
        position: CyclePosition,
        signals: CycleSignalSet,
    ) -> SectorRanking:
        commodity_regime = _classify_commodity_regime(signals)

        tilts = _lookup_sector_tilts(
            position.economic_phase,
            position.rate_environment,
            commodity_regime,
        )

        # Apply commodity overlays
        # Energy boom / bust
        if signals.energy_trend == "rising":
            overlay = COMMODITY_SECTOR_OVERLAY.get("energy_boom", {})
        elif signals.energy_trend == "falling":
            overlay = COMMODITY_SECTOR_OVERLAY.get("energy_bust", {})
        else:
            overlay = {}
        for sector, delta in overlay.items():
            tilts[sector] = tilts.get(sector, 0.0) + delta

        # Metals boom / bust
        if signals.metals_trend == "rising":
            overlay = COMMODITY_SECTOR_OVERLAY.get("metals_boom", {})
        elif signals.metals_trend == "falling":
            overlay = COMMODITY_SECTOR_OVERLAY.get("metals_bust", {})
        else:
            overlay = {}
        for sector, delta in overlay.items():
            tilts[sector] = tilts.get(sector, 0.0) + delta

        # Food boom / bust
        if signals.food_trend == "rising":
            overlay = COMMODITY_SECTOR_OVERLAY.get("food_boom", {})
        elif signals.food_trend == "falling":
            overlay = COMMODITY_SECTOR_OVERLAY.get("food_bust", {})
        else:
            overlay = {}
        for sector, delta in overlay.items():
            tilts[sector] = tilts.get(sector, 0.0) + delta

        # Confidence scaling
        scale = _confidence_scale(position.confidence)
        tilts = {k: _cap(v * scale) for k, v in tilts.items()}

        return SectorRanking(
            COMMUNICATION_SERVICES=tilts.get("COMMUNICATION_SERVICES", 0.0),
            CONSUMER_DISCRETIONARY=tilts.get("CONSUMER_DISCRETIONARY", 0.0),
            CONSUMER_STAPLES=tilts.get("CONSUMER_STAPLES", 0.0),
            ENERGY=tilts.get("ENERGY", 0.0),
            FINANCIALS=tilts.get("FINANCIALS", 0.0),
            HEALTH_CARE=tilts.get("HEALTH_CARE", 0.0),
            INDUSTRIALS=tilts.get("INDUSTRIALS", 0.0),
            INFORMATION_TECHNOLOGY=tilts.get("INFORMATION_TECHNOLOGY", 0.0),
            MATERIALS=tilts.get("MATERIALS", 0.0),
            REAL_ESTATE=tilts.get("REAL_ESTATE", 0.0),
            UTILITIES=tilts.get("UTILITIES", 0.0),
        )


class IndustrySuggestor:
    """Produce ``IndustryRanking`` from sector tilts + industry relative maps."""

    # Map from IndustryRanking field names → (sector, industry_key)
    _FIELD_SECTOR_MAP: Dict[str, tuple] = {
        "energy_equipment_services": ("ENERGY", "energy_equipment_services"),
        "oil_gas_consumable_fuels": ("ENERGY", "oil_gas_consumable_fuels"),
        "chemicals": ("MATERIALS", "chemicals"),
        "metals_mining": ("MATERIALS", "metals_mining"),
        "construction_materials": ("MATERIALS", "construction_materials"),
        "capital_goods": ("INDUSTRIALS", "capital_goods"),
        "transportation": ("INDUSTRIALS", "transportation"),
        "commercial_prof_services": ("INDUSTRIALS", "commercial_prof_services"),
        "automobiles_components": ("CONSUMER_DISCRETIONARY", "automobiles_components"),
        "consumer_durables": ("CONSUMER_DISCRETIONARY", "consumer_durables"),
        "retailing": ("CONSUMER_DISCRETIONARY", "retailing"),
        "food_beverage_tobacco": ("CONSUMER_STAPLES", "food_beverage_tobacco"),
        "household_products": ("CONSUMER_STAPLES", "household_products"),
        "banks": ("FINANCIALS", "banks"),
        "diversified_financials": ("FINANCIALS", "diversified_financials"),
        "insurance": ("FINANCIALS", "insurance"),
        "real_estate_fin": ("FINANCIALS", "real_estate_fin"),
        "software_services": ("INFORMATION_TECHNOLOGY", "software_services"),
        "tech_hardware": ("INFORMATION_TECHNOLOGY", "tech_hardware"),
        "semiconductors": ("INFORMATION_TECHNOLOGY", "semiconductors"),
        "pharma_biotech": ("HEALTH_CARE", "pharma_biotech"),
        "health_care_equipment": ("HEALTH_CARE", "health_care_equipment"),
        "electric_utilities": ("UTILITIES", "electric_utilities"),
        "renewable_electricity": ("UTILITIES", "renewable_electricity"),
        "media_entertainment": ("COMMUNICATION_SERVICES", "media_entertainment"),
        "telecom_services": ("COMMUNICATION_SERVICES", "telecom_services"),
    }

    def suggest(
        self,
        position: CyclePosition,
        sectors: SectorRanking,
    ) -> IndustryRanking:
        # Look up relative industry tilts
        key = (position.economic_phase, position.rate_environment)
        industry_map = INDUSTRY_CYCLE_MAP.get(
            key, INDUSTRY_CYCLE_MAP.get(("neutral", "neutral"), {})
        )

        sector_dict = sectors.as_dict()
        industry_tilts: Dict[str, float] = {}

        for field, (sector, ind_key) in self._FIELD_SECTOR_MAP.items():
            sector_tilt = sector_dict.get(sector, 0.0)
            relative_tilt = industry_map.get(sector, {}).get(ind_key, 0.0)
            industry_tilts[field] = _cap(sector_tilt + relative_tilt)

        return IndustryRanking(**industry_tilts)
