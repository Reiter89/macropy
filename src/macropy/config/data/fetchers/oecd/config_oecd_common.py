"""Shared OECD request settings, geographic coverage, and source metadata.

Frequency-specific fetchers and configurations import common identifiers and
metadata here. Dataset selectors live in the corresponding frequency config.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from macropy.config.data.config_source_metadata import EconomicSourceConfig
from macropy.config.data.fetchers.oecd.config_oecd_quarterly import (
    OECD_AHPI_DEFAULT_CONCEPTS,
    OECD_CLI_MEASURES,
    OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT,
    OECD_KEI_MEASURE_OUT,
    OECD_KEI_QUARTER_END_CONCEPTS,
    OECD_PDB_QUARTERLY_SERIES,
    OECD_QNA_GDP_CONCEPT,
    OECD_QSA_ENTRY_OUT,
    OECD_ULC_CONCEPT,
)

# ============================================================================
# OECD SDMX API
# ============================================================================

#: OECD public SDMX REST base URL.
OECD_SDMX_BASE: str = "https://sdmx.oecd.org/public/rest"

#: DF_FINMARK dataflow identifier (Financial Market Statistics).
OECD_FINMARK_FLOW: str = "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0"

#: HTTP timeout in seconds.
OECD_TIMEOUT: int = 90

#: Retry count for transient HTTP errors.
OECD_RETRY: int = 2
OECD_REQUEST_DELAY: float = 5.0

# ============================================================================
# IMF DATAMAPPER API
# ============================================================================

#: IMF DataMapper REST base URL.
DATAMAPPER_BASE_URL: str = "https://www.imf.org/external/datamapper/api/v1"

#: Full URL for the ``rltir`` indicator (Real Long-Term Interest Rate).
DATAMAPPER_RLTIR_URL: str = f"{DATAMAPPER_BASE_URL}/rltir"

DATAMAPPER_SUPPLEMENT_CONFIG: Dict[str, object] = {
    "source_name": "IMF_DATAMAPPER",
    "base_url": DATAMAPPER_BASE_URL,
    "indicator": "rltir",
    "output_concept": "REAL_YIELD_LT",
    "coverage": "non_oecd_only",
}

# ============================================================================
# MEASURE CODES
# ============================================================================

#: OECD DF_FINMARK measure codes → source-agnostic output column names.
OECD_MEASURE_OUT: Dict[str, str] = {
    "IRLT": "GOV_BOND_YIELD_LT",  # 10-yr government bond yield
    "IR3TIB": "MONEY_MARKET_RATE",  # 3-month interbank rate
    "LI": "OECD_CLI",  # composite leading indicator
    "BCICP": "BUSINESS_CONFIDENCE",  # composite business confidence
    "CCICP": "CONSUMER_CONFIDENCE",  # composite consumer confidence
    "SHARE": "SHARE_PRICE_INDEX",  # share-price index, 2015=100
}

#: Measures fetched by default.
OECD_DEFAULT_MEASURES: List[str] = ["IRLT", "IR3TIB"]
OECD_RATE_KEY_SUFFIX: str = ".PA._Z._Z._Z._Z.N"

# ============================================================================
# CONCEPT LISTS  (parallel to BIS_CONCEPTS / BIS_LEVEL_CONCEPTS)
# ============================================================================

#: Raw output columns returned by OECD annual and quarterly fetchers.
OECD_DEFAULT_OUT_CONCEPTS: List[str] = [
    "GOV_BOND_YIELD_LT",  # OECD IRLT
    "MONEY_MARKET_RATE",  # OECD IR3TIB
    "REAL_YIELD_LT",  # IMF DataMapper rltir supplement for non-OECD areas
]

# Native quarterly concepts. REAL_YIELD_LT is intentionally excluded because
# its DataMapper supplement is annual and must not be disguised as quarterly.
OECD_QUARTERLY_OUT_CONCEPTS: List[str] = [
    "GOV_BOND_YIELD_LT",
    "MONEY_MARKET_RATE",
    "OECD_CLI",
    "BUSINESS_CONFIDENCE",
    "CONSUMER_CONFIDENCE",
    "SHARE_PRICE_INDEX",
    "OECD_HOURLY_EARNINGS_MANUFACTURING",
    *OECD_QSA_ENTRY_OUT.values(),
    OECD_QNA_GDP_CONCEPT,
    OECD_ULC_CONCEPT,
    OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT,
    *OECD_KEI_MEASURE_OUT.values(),
    *OECD_AHPI_DEFAULT_CONCEPTS,
]

OECD_OUTPUT_CONCEPTS: List[str] = list(
    dict.fromkeys(OECD_DEFAULT_OUT_CONCEPTS + OECD_QUARTERLY_OUT_CONCEPTS)
)
OECD_DATASET_BY_CONCEPT: Dict[str, str] = {
    **dict.fromkeys(OECD_OUTPUT_CONCEPTS, "DF_FINMARK"),
    **{OECD_MEASURE_OUT[measure]: "DF_CLI" for measure in OECD_CLI_MEASURES},
    **dict.fromkeys(OECD_KEI_MEASURE_OUT.values(), "DF_KEI"),
    OECD_QNA_GDP_CONCEPT: "DF_QNA",
    OECD_ULC_CONCEPT: "DF_PDB_ULC_Q",
    OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT: "DF_PDB_ULC_Q",
    "OECD_HOURLY_EARNINGS_MANUFACTURING": "DF_HOU_EAR",
    **dict.fromkeys(OECD_QSA_ENTRY_OUT.values(), "DF_QSA"),
    **dict.fromkeys(OECD_AHPI_DEFAULT_CONCEPTS, "DF_HOUSE_PRICES"),
}
OECD_SERIES_METADATA: Dict[str, Dict[str, str]] = {
    "GOV_BOND_YIELD_LT": {
        "description": "Long-term government bond yield, percent per annum.",
        "kind": "rate",
        "unit": "percent per annum (PA)",
        "seasonal_adjustment": "not applicable",
        "provider_transformation": "non-transformed provider rate",
        "category": "financial_conditions",
        "native_frequency": "mixed",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    "MONEY_MARKET_RATE": {
        "description": "Three-month interbank rate, percent per annum.",
        "kind": "rate",
        "unit": "percent per annum (PA)",
        "seasonal_adjustment": "not applicable",
        "provider_transformation": "non-transformed provider rate",
        "category": "financial_conditions",
        "native_frequency": "mixed",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    "OECD_CLI": {
        "description": "OECD composite leading indicator index.",
        "kind": "index",
        "unit": "index (IX)",
        "seasonal_adjustment": "amplitude adjusted (AA)",
        "provider_transformation": "index level (IX); OECD harmonised methodology",
        "category": "leading_indicators",
        "native_frequency": "M",
        "quarterly_aggregation": "mean of monthly index levels",
    },
    "BUSINESS_CONFIDENCE": {
        "description": "OECD composite business confidence index.",
        "kind": "index",
        "unit": "index (IX)",
        "seasonal_adjustment": "amplitude adjusted (AA)",
        "provider_transformation": "index level (IX); OECD harmonised methodology",
        "category": "confidence",
        "native_frequency": "M",
        "quarterly_aggregation": "mean of monthly index levels",
    },
    "CONSUMER_CONFIDENCE": {
        "description": "OECD composite consumer confidence index.",
        "kind": "index",
        "unit": "index (IX)",
        "seasonal_adjustment": "amplitude adjusted (AA)",
        "provider_transformation": "index level (IX); OECD harmonised methodology",
        "category": "confidence",
        "native_frequency": "M",
        "quarterly_aggregation": "mean of monthly index levels",
    },
    "SHARE_PRICE_INDEX": {
        "description": "OECD share-price index.",
        "kind": "index",
        "unit": "index (IX); provider reference base",
        "seasonal_adjustment": "not applicable",
        "provider_transformation": "non-transformed provider index level",
        "category": "financial_conditions",
        "native_frequency": "M",
        "quarterly_aggregation": "last monthly observation in quarter",
    },
    "OECD_RETAIL_TRADE_VOLUME": {
        "description": "Retail trade volume index, except motor vehicles and motorcycles.",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "index level; no provider growth transformation",
        "category": "output",
        "native_frequency": "M",
        "quarterly_aggregation": "mean of monthly index levels",
    },
    "OECD_PASSENGER_CAR_REGISTRATIONS_INDEX": {
        "description": "Passenger-car registrations index.",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "index level; no provider growth transformation",
        "category": "output",
        "native_frequency": "M",
        "quarterly_aggregation": "mean of monthly index levels",
    },
    "OECD_DWELLING_PERMITS_INDEX": {
        "description": "Permits issued for dwellings index.",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "index level; no provider growth transformation",
        "category": "housing_activity",
        "native_frequency": "Q",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    "OECD_MONEY_M1_INDEX": {
        "description": "OECD narrow-money (M1) index, based on national stock series.",
        "kind": "index",
        "unit": "index; provider base year",
        "price_basis": "current prices",
        "seasonal_adjustment": "calendar and seasonally adjusted (Y)",
        "provider_transformation": "OECD-calculated index level (IX); no transformation (_Z)",
        "category": "monetary",
        "native_frequency": "M",
        "quarterly_aggregation": "last monthly observation in quarter",
    },
    "OECD_MONEY_M3_INDEX": {
        "description": "OECD broad-money (M3) index, based on national stock series.",
        "kind": "index",
        "unit": "index; provider base year",
        "price_basis": "current prices",
        "seasonal_adjustment": "calendar and seasonally adjusted (Y)",
        "provider_transformation": "OECD-calculated index level (IX); no transformation (_Z)",
        "category": "monetary",
        "native_frequency": "M",
        "quarterly_aggregation": "last monthly observation in quarter",
    },
    OECD_QNA_GDP_CONCEPT: {
        "description": "OECD GDP, chain-linked volume and calendar/seasonally adjusted; separately named validation series.",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "chain_linked_volume",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "non-transformed provider value",
        "category": "output_validation",
        "native_frequency": "Q",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    "OECD_HOURLY_EARNINGS_MANUFACTURING": {
        "description": "Hourly earnings index in manufacturing.",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "index level; no provider growth transformation",
        "category": "labour",
        "native_frequency": "Q",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    OECD_ULC_CONCEPT: {
        "description": "Employment-based unit labour cost index.",
        "kind": "index",
        "unit": "index (IX), provider base year 2015",
        "price_basis": "current prices (V)",
        "seasonal_adjustment": "seasonally adjusted, not calendar adjusted (S)",
        "provider_transformation": "index level (IX); transformation not applicable (_Z)",
        "category": "labour_productivity",
        "native_frequency": "Q",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT: {
        "description": "GDP per person employed, an employment-based productivity index.",
        "kind": "index",
        "unit": "index; provider base year 2015",
        "price_basis": "constant prices (Q)",
        "seasonal_adjustment": "seasonally adjusted, not calendar adjusted (S)",
        "provider_transformation": "index level (IX); transformation not applicable (_Z)",
        "category": "labour_productivity",
        "native_frequency": "Q",
        "quarterly_aggregation": "native quarterly provider observation",
    },
    "OECD_QSA_HH_NPISH_DISPOSABLE_INCOME_GROSS_XDC": {
        "description": "Gross disposable income of households and NPISH.",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "current_prices",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "non-transformed provider value",
        "category": "sector_accounts",
        "native_frequency": "Q",
    },
    "OECD_QSA_HH_NPISH_GROSS_SAVING_XDC": {
        "description": "Gross saving of households and NPISH.",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "current_prices",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "non-transformed provider value",
        "category": "sector_accounts",
        "native_frequency": "Q",
    },
    "OECD_QSA_HH_NPISH_NET_LENDING_XDC": {
        "description": "Net lending (+) / net borrowing (-) of households and NPISH.",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "current_prices",
        "seasonal_adjustment": "calendar and seasonally adjusted",
        "provider_transformation": "non-transformed provider value",
        "category": "sector_accounts",
        "native_frequency": "Q",
    },
    "OECD_HOUSE_PRICE_NOMINAL": {
        "description": "Nominal residential property price index.",
        "kind": "index",
        "unit": "index_2015",
        "price_basis": "nominal",
        "seasonal_adjustment": "SA",
        "provider_transformation": "index",
    },
    "OECD_HOUSE_PRICE_REAL": {
        "description": "Real residential property price index.",
        "kind": "index",
        "unit": "index_2015",
        "price_basis": "real",
        "seasonal_adjustment": "SA",
        "provider_transformation": "index",
    },
    "OECD_RENT_PRICE_INDEX": {
        "description": "Residential rent price index.",
        "kind": "index",
        "unit": "index_2015",
        "seasonal_adjustment": "SA",
        "provider_transformation": "index",
    },
    "OECD_HOUSE_PRICE_TO_RENT": {
        "description": "Nominal house-price to rent-price ratio index.",
        "kind": "ratio_index",
        "unit": "index_2015",
        "seasonal_adjustment": "SA",
        "provider_transformation": "ratio_index",
    },
    "OECD_HOUSE_PRICE_TO_INCOME": {
        "description": "House-price to disposable-income ratio index.",
        "kind": "ratio_index",
        "unit": "index_2015",
        "seasonal_adjustment": "SA",
        "provider_transformation": "ratio_index",
    },
}

#: Columns that are price levels and receive HP decomposition.
OECD_LEVEL_CONCEPTS: List[str] = [
    "GOV_BOND_YIELD_LT",
    "MONEY_MARKET_RATE",
    "REAL_YIELD_LT",
    "OECD_CLI",
    "BUSINESS_CONFIDENCE",
    "CONSUMER_CONFIDENCE",
    "SHARE_PRICE_INDEX",
    "OECD_HOURLY_EARNINGS_MANUFACTURING",
    OECD_QNA_GDP_CONCEPT,
    OECD_ULC_CONCEPT,
    OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT,
    *OECD_KEI_MEASURE_OUT.values(),
    *OECD_AHPI_DEFAULT_CONCEPTS,
]

#: Derived column names added by ``DerivedIndicators.add_yield_signals()``.
OECD_DERIVED_SIGNAL_CONCEPTS: List[str] = [
    "YIELD_CURVE_SLOPE",  # GOV_BOND_YIELD_LT − CB_POLICY_RATE
    "REAL_YIELD_LT",  # GOV_BOND_YIELD_LT − PCPIPCH (or DataMapper rltir)
    "REAL_SHORT_RATE",  # MONEY_MARKET_RATE − PCPIPCH
]
OECD_SOURCE_CONFIG = EconomicSourceConfig(
    source_name="OECD",
    dataset_id=OECD_FINMARK_FLOW,
    base_url=OECD_SDMX_BASE,
    native_frequency="mixed",
    default_concepts=tuple(OECD_DEFAULT_MEASURES),
    level_concepts=tuple(OECD_LEVEL_CONCEPTS),
    output_concepts=tuple(OECD_OUTPUT_CONCEPTS),
    derived_signal_concepts=tuple(OECD_DERIVED_SIGNAL_CONCEPTS),
    supplements=(DATAMAPPER_SUPPLEMENT_CONFIG,),
    supported_frequencies=("A", "Q"),
    frequency_concepts={
        "A": tuple(OECD_DEFAULT_OUT_CONCEPTS),
        "Q": tuple(OECD_QUARTERLY_OUT_CONCEPTS),
    },
    aggregation_rules={
        **dict.fromkeys(OECD_OUTPUT_CONCEPTS, "mean"),
        "SHARE_PRICE_INDEX": "last",
        **dict.fromkeys(OECD_KEI_QUARTER_END_CONCEPTS, "last"),
        **dict.fromkeys(OECD_PDB_QUARTERLY_SERIES, "last"),
        **dict.fromkeys(OECD_AHPI_DEFAULT_CONCEPTS, "last"),
    },
    release_lags={
        "GOV_BOND_YIELD_LT": 0,
        "MONEY_MARKET_RATE": 0,
        "REAL_YIELD_LT": 1,
        "YIELD_CURVE_SLOPE": 0,
        "REAL_SHORT_RATE": 1,
        "REAL_POLICY_RATE": 1,
        "OECD_CLI": 1,
        "BUSINESS_CONFIDENCE": 1,
        "CONSUMER_CONFIDENCE": 1,
        "SHARE_PRICE_INDEX": 0,
        "OECD_RETAIL_TRADE_VOLUME": 1,
        "OECD_PASSENGER_CAR_REGISTRATIONS_INDEX": 1,
        "OECD_DWELLING_PERMITS_INDEX": 1,
        OECD_QNA_GDP_CONCEPT: 1,
        OECD_ULC_CONCEPT: 1,
        OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT: 1,
        "OECD_HOURLY_EARNINGS_MANUFACTURING": 1,
        **dict.fromkeys(OECD_AHPI_DEFAULT_CONCEPTS, 1),
    },
)


def source_config_for_frequency(frequency: str) -> EconomicSourceConfig:
    """Return an OECD source config scoped to annual or quarterly outputs."""
    selected_frequency = frequency.strip().upper()
    if selected_frequency not in {"A", "Q"}:
        raise ValueError(
            "OECD source frequency must be annual ('A') or quarterly ('Q')."
        )
    concepts = tuple(OECD_SOURCE_CONFIG.frequency_concepts[selected_frequency])
    concept_set = set(concepts)
    relevant_lags = concept_set | set(OECD_SOURCE_CONFIG.derived_signal_concepts)
    return replace(
        OECD_SOURCE_CONFIG,
        default_concepts=tuple(
            concept
            for concept in OECD_SOURCE_CONFIG.default_concepts
            if concept in concept_set
        ),
        level_concepts=tuple(
            concept
            for concept in OECD_SOURCE_CONFIG.level_concepts
            if concept in concept_set
        ),
        output_concepts=concepts,
        supplements=(
            OECD_SOURCE_CONFIG.supplements if selected_frequency == "A" else ()
        ),
        supported_frequencies=(selected_frequency,),
        frequency_concepts={selected_frequency: concepts},
        aggregation_rules={
            concept: rule
            for concept, rule in OECD_SOURCE_CONFIG.aggregation_rules.items()
            if concept in concept_set
        },
        release_lags={
            concept: lag
            for concept, lag in OECD_SOURCE_CONFIG.release_lags.items()
            if concept in relevant_lags
        },
    )


OECD_ANNUAL_SOURCE_CONFIG = source_config_for_frequency("A")
OECD_QUARTERLY_SOURCE_CONFIG = source_config_for_frequency("Q")
