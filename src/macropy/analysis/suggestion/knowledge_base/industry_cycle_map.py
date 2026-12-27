"""Industry-level (GICS L2) cycle knowledge base.

Maps each GICS L1 sector to a dict of ``{industry: relative_tilt}`` that
represents the intra-sector tilt *relative to* the parent sector score.
The engine adds this to the sector tilt to produce the final industry score.

Positive = more OW than the sector; Negative = more UW than the sector.
Scale: −1.5 to +1.5 (the sector tilt already carries the macro direction).

Industries that are not listed default to 0.0 (in line with the sector).

Phase-specific overrides are keyed by ``(economic_phase, rate_environment)``;
the "neutral" fallback is keyed ``("neutral", "neutral")``.
"""

from __future__ import annotations

from typing import Dict, Tuple

_Key = Tuple[str, str]  # (economic_phase, rate_environment)
_Sector = str
_Industry = str
_Tilt = float

# Dict structure: {(phase, rate_env): {sector: {industry: relative_tilt}}}
INDUSTRY_CYCLE_MAP: Dict[_Key, Dict[_Sector, Dict[_Industry, _Tilt]]] = {
    # ====================================================================
    # EXPANSION phase
    # ====================================================================
    ("expansion", "neutral"): {
        "ENERGY": {
            "oil_gas_consumable_fuels": 0.5,
            "energy_equipment_services": -0.5,  # services lag E&P in early expansion
        },
        "MATERIALS": {
            "metals_mining": 0.5,
            "chemicals": -0.5,
            "construction_materials": 0.5,
        },
        "INDUSTRIALS": {
            "capital_goods": 0.5,
            "transportation": 0.5,
            "commercial_prof_services": -0.3,
        },
        "CONSUMER_DISCRETIONARY": {
            "automobiles_components": 0.5,
            "retailing": 0.3,
            "consumer_durables": 0.0,
        },
        "FINANCIALS": {
            "banks": 0.5,
            "diversified_financials": 0.3,
            "insurance": -0.2,
            "real_estate_fin": -0.3,
        },
        "INFORMATION_TECHNOLOGY": {
            "software_services": 0.3,
            "semiconductors": 0.5,
            "tech_hardware": 0.0,
        },
        "UTILITIES": {
            "renewable_electricity": 0.3,
            "electric_utilities": -0.3,
        },
    },
    ("expansion", "tightening"): {
        "FINANCIALS": {
            "banks": 0.8,  # steep curve / higher NIM
            "insurance": 0.3,
            "diversified_financials": 0.0,
            "real_estate_fin": -0.8,  # rate-sensitive vehicle
        },
        "ENERGY": {
            "oil_gas_consumable_fuels": 0.5,
            "energy_equipment_services": 0.3,
        },
        "INFORMATION_TECHNOLOGY": {
            "software_services": 0.0,
            "semiconductors": -0.3,  # stretched multiples
            "tech_hardware": -0.2,
        },
        "REAL_ESTATE": {
            "electric_utilities": -0.5,  # proxy for RE sensitivity
        },
    },
    # ====================================================================
    # SLOWDOWN phase
    # ====================================================================
    ("slowdown", "neutral"): {
        "ENERGY": {
            "oil_gas_consumable_fuels": 0.5,
            "energy_equipment_services": 0.0,
        },
        "MATERIALS": {
            "metals_mining": 0.3,
            "chemicals": 0.0,
            "construction_materials": -0.5,  # CapEx slows
        },
        "HEALTH_CARE": {
            "pharma_biotech": 0.5,
            "health_care_equipment": -0.2,
        },
        "CONSUMER_STAPLES": {
            "food_beverage_tobacco": 0.5,
            "household_products": 0.0,
        },
        "INDUSTRIALS": {
            "capital_goods": -0.5,
            "transportation": 0.0,
            "commercial_prof_services": 0.2,
        },
    },
    ("slowdown", "tightening"): {
        "CONSUMER_STAPLES": {
            "food_beverage_tobacco": 0.5,
            "household_products": 0.3,
        },
        "HEALTH_CARE": {
            "pharma_biotech": 0.5,
            "health_care_equipment": -0.2,
        },
        "FINANCIALS": {
            "banks": 0.3,  # net interest still ok
            "real_estate_fin": -0.8,
            "diversified_financials": 0.0,
        },
        "ENERGY": {
            "oil_gas_consumable_fuels": 0.3,
            "energy_equipment_services": 0.2,
        },
    },
    # ====================================================================
    # CONTRACTION phase
    # ====================================================================
    ("contraction", "neutral"): {
        "HEALTH_CARE": {
            "pharma_biotech": 0.5,
            "health_care_equipment": 0.2,
        },
        "CONSUMER_STAPLES": {
            "food_beverage_tobacco": 0.5,
            "household_products": 0.3,
        },
        "UTILITIES": {
            "electric_utilities": 0.3,
            "renewable_electricity": 0.0,
        },
        "FINANCIALS": {
            "banks": -0.8,  # credit losses
            "real_estate_fin": -0.8,
            "diversified_financials": -0.3,
            "insurance": 0.2,  # defensive float
        },
        "MATERIALS": {
            "metals_mining": -0.8,
            "construction_materials": -0.8,
            "chemicals": -0.3,
        },
        "INDUSTRIALS": {
            "capital_goods": -0.8,
            "transportation": -0.5,
        },
        "CONSUMER_DISCRETIONARY": {
            "automobiles_components": -0.8,
            "consumer_durables": -0.8,
            "retailing": -0.5,
        },
    },
    ("contraction", "easing"): {
        "REAL_ESTATE": {
            "electric_utilities": 0.3,  # rate relief
        },
        "INFORMATION_TECHNOLOGY": {
            "software_services": 0.3,  # durable revenues
            "semiconductors": -0.2,
        },
        "HEALTH_CARE": {
            "pharma_biotech": 0.5,
            "health_care_equipment": 0.0,
        },
        "FINANCIALS": {
            "banks": -0.5,  # credit losses still present
            "real_estate_fin": -0.3,  # slight relief from rates
        },
    },
    # ====================================================================
    # RECOVERY phase
    # ====================================================================
    ("recovery", "neutral"): {
        "CONSUMER_DISCRETIONARY": {
            "automobiles_components": 0.5,
            "retailing": 0.5,
            "consumer_durables": 0.3,
        },
        "INDUSTRIALS": {
            "capital_goods": 0.5,
            "transportation": 0.5,
            "commercial_prof_services": 0.0,
        },
        "FINANCIALS": {
            "banks": 0.5,
            "diversified_financials": 0.3,
            "insurance": 0.0,
            "real_estate_fin": 0.3,
        },
        "MATERIALS": {
            "metals_mining": 0.3,
            "construction_materials": 0.5,
            "chemicals": 0.0,
        },
        "INFORMATION_TECHNOLOGY": {
            "software_services": 0.5,
            "semiconductors": 0.8,
            "tech_hardware": 0.3,
        },
    },
    ("recovery", "easing"): {
        "REAL_ESTATE": {
            "electric_utilities": 0.5,  # direct rate benefit
        },
        "INFORMATION_TECHNOLOGY": {
            "software_services": 0.5,
            "semiconductors": 1.0,  # early cyclical + duration play
        },
        "CONSUMER_DISCRETIONARY": {
            "automobiles_components": 0.8,
            "retailing": 0.5,
        },
        "FINANCIALS": {
            "banks": 0.3,
            "real_estate_fin": 0.8,
        },
    },
    # ====================================================================
    # Neutral fallback
    # ====================================================================
    ("neutral", "neutral"): {
        sector: {}
        for sector in [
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
    },
}
