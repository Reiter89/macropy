"""BIS fetcher configuration.

Documents the BIS dataflow identifiers and series dimensions used by the
fetchers in ``macropy.data``. Constants here are referenced by the fetcher
implementations; keep them in sync if the BIS API changes.

Fetchers
--------
:class:`~macropy.data.BisPolicyRateFetcher`
    Dataset : ``BIS,WS_CBPOL,1.0``  (Central Bank Policy Rates)
    Key     : ``M.{ISO2_AREAS}``
    Output  : ``CB_POLICY_RATE``  (end-of-year policy rate, % p.a., annual)

    Note: The former WS_SPP dataset (10Y-3M sovereign yield spread) was
    restructured in 2025 to contain residential property prices.  WS_CBPOL
    is the closest available BIS monetary-cycle indicator.

:class:`~macropy.data.BisCreditFetcher`
    Dataset : ``BIS,WS_CREDIT_GAP,1.0``  (Credit-to-GDP Gaps)
    Key (ratio) : ``Q.{ISO2_AREAS}.P.A.A``  (CG_DTYPE=A = actual ratio)
    Key (gap)   : ``Q.{ISO2_AREAS}.P.A.C``  (CG_DTYPE=C = Basel III gap)
    Output  : ``CREDIT_TO_GDP`` (% of GDP, Q4) and ``CREDIT_GAP`` (pp vs trend, Q4)

    Note: The former WS_TC dataset ("Total Credit") was removed from the
    BIS SDMX catalogue in 2025.  WS_CREDIT_GAP CG_DTYPE=A provides the
    identical credit-to-GDP ratio series.  CG_DTYPE=C is the Basel III
    countercyclical capital buffer gap (actual ratio minus HP-filtered trend).

:class:`~macropy.data.BisDebtServiceFetcher`
    Dataset : ``BIS,WS_DSR,1.0``  (Debt Service Ratios)
    Key     : ``Q.{ISO2_AREAS}.P``  (total private non-financial sector)
    Dims    : FREQ · BORROWERS_CTY · DSR_BORROWERS
    Output  : ``DEBT_SERVICE_RATIO``  (% of income, annual Q4 value)

    BIS's flagship early-warning indicator for banking crises: it measures
    the share of income used to service principal and interest on all private
    non-financial sector debt.  Available for 32 economies.

:class:`~macropy.data.BisPropertyPriceFetcher`
    Dataset : ``BIS,WS_SPP,1.0``  (Residential Property Prices)
    Key     : ``Q.{ISO2_AREAS}.R.628``  (real price index, base year 2010=100)
    Dims    : FREQ · REF_AREA · VALUE · UNIT_MEASURE
    Output  : ``HOUSE_PRICE_REAL``  (index 2010=100, annual Q4 value)

    Real residential property price index.  House price cycles co-move
    tightly with the credit cycle and are a leading indicator of financial
    crises (BIS EWI literature).  Available for 57 economies.

:class:`~macropy.data.BisEerFetcher`
    Dataset : ``BIS,WS_EER,1.0``  (Effective Exchange Rates)
    Key     : ``M.R.B.{ISO2_AREAS}``  (real, broad basket, monthly)
    Dims    : FREQ · EER_TYPE · EER_BASKET · REF_AREA
    Output  : ``REER``  (index 2020=100, annual mean of monthly values)

    Real effective exchange rate (BIS broad basket, CPI-deflated).  REER
    misalignment is a leading indicator of currency crises and external
    stress; feeds naturally into GrowthAtRisk and vulnerability models.
    Available for 64 economies including the euro area (XM).
"""

from __future__ import annotations

from typing import Dict, List

from macropy.config.data.config_source_metadata import EconomicSourceConfig

# ---------------------------------------------------------------------------
# Shared base URL
# ---------------------------------------------------------------------------

BIS_BASE_URL: str = "https://stats.bis.org/api/v2"

# Maximum number of ISO-2 area codes per request. BIS can return HTTP 406
# when too many codes are concatenated in the key dimension.
# 10 is safely within limits; increase only if BIS lifts the restriction.
BIS_BATCH_SIZE: int = 10

# ---------------------------------------------------------------------------
# Dataset coverage
# ---------------------------------------------------------------------------
# Source-specific country coverage belongs in config so fetchers can focus on
# request construction, parsing, and source-local processing.

# ISO-2 countries supported by BIS WS_CBPOL (central bank policy rates).
POLICY_RATE_SUPPORTED_AREAS: Dict[str, str] = {
    "AR": "AR",
    "AT": "AT",
    "AU": "AU",
    "BE": "BE",
    "BR": "BR",
    "CA": "CA",
    "CH": "CH",
    "CL": "CL",
    "CN": "CN",
    "CO": "CO",
    "CZ": "CZ",
    "DE": "DE",
    "DK": "DK",
    "ES": "ES",
    "FR": "FR",
    "GB": "GB",
    "GR": "GR",
    "HK": "HK",
    "HR": "HR",
    "HU": "HU",
    "ID": "ID",
    "IL": "IL",
    "IN": "IN",
    "IS": "IS",
    "IT": "IT",
    "JP": "JP",
    "KR": "KR",
    "KW": "KW",
    "MA": "MA",
    "MK": "MK",
    "MX": "MX",
    "MY": "MY",
    "NL": "NL",
    "NO": "NO",
    "NZ": "NZ",
    "PE": "PE",
    "PH": "PH",
    "PL": "PL",
    "PT": "PT",
    "RO": "RO",
    "RS": "RS",
    "RU": "RU",
    "SA": "SA",
    "SE": "SE",
    "TH": "TH",
    "TR": "TR",
    "US": "US",
    "XM": "XM",
    "ZA": "ZA",
}

# Euro area members in WS_CBPOL: BIS only reports their national central bank
# rate up to euro-area accession. Post-accession data is published under XM.
POLICY_RATE_EURO_AREA_MEMBERS: List[str] = [
    "AT",
    "BE",
    "CY",
    "DE",
    "EE",
    "ES",
    "FI",
    "FR",
    "GR",
    "HR",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "MT",
    "NL",
    "PT",
    "SI",
    "SK",
]

# ISO-2 country codes supported by BIS WS_CREDIT_GAP (44 countries).
CREDIT_SUPPORTED_AREAS: List[str] = [
    "AR",
    "AT",
    "AU",
    "BE",
    "BR",
    "CA",
    "CH",
    "CL",
    "CN",
    "CO",
    "CZ",
    "DE",
    "DK",
    "ES",
    "FI",
    "FR",
    "GB",
    "GR",
    "HK",
    "HU",
    "ID",
    "IE",
    "IL",
    "IN",
    "IT",
    "JP",
    "KR",
    "LU",
    "MX",
    "MY",
    "NL",
    "NO",
    "NZ",
    "PL",
    "PT",
    "RU",
    "SA",
    "SE",
    "SG",
    "TH",
    "TR",
    "US",
    "ZA",
    "XM",
]

# ISO-2 country codes supported by BIS WS_DSR (32 economies).
DSR_SUPPORTED_AREAS: List[str] = [
    "AU",
    "BE",
    "BR",
    "CA",
    "CH",
    "CN",
    "CZ",
    "DE",
    "DK",
    "ES",
    "FI",
    "FR",
    "GB",
    "HK",
    "HU",
    "ID",
    "IN",
    "IT",
    "JP",
    "KR",
    "MX",
    "MY",
    "NL",
    "NO",
    "PL",
    "PT",
    "RU",
    "SE",
    "TH",
    "TR",
    "US",
    "ZA",
]

# ISO-2 country codes supported by BIS WS_SPP (57 individual economies).
SPP_SUPPORTED_AREAS: List[str] = [
    "AT",
    "AU",
    "BE",
    "BG",
    "BR",
    "CA",
    "CH",
    "CL",
    "CN",
    "CO",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GB",
    "GR",
    "HK",
    "HR",
    "HU",
    "ID",
    "IE",
    "IL",
    "IN",
    "IS",
    "IT",
    "JP",
    "KR",
    "LT",
    "LU",
    "LV",
    "MA",
    "MK",
    "MT",
    "MX",
    "MY",
    "NL",
    "NO",
    "NZ",
    "PE",
    "PH",
    "PL",
    "PT",
    "RO",
    "RS",
    "RU",
    "SE",
    "SG",
    "SI",
    "SK",
    "TH",
    "TR",
    "US",
    "ZA",
]

# ISO-2 country codes supported by BIS WS_EER REER broad basket.
EER_SUPPORTED_AREAS: List[str] = [
    "AE",
    "AR",
    "AT",
    "AU",
    "BA",
    "BE",
    "BG",
    "BR",
    "CA",
    "CH",
    "CL",
    "CN",
    "CO",
    "CY",
    "CZ",
    "DE",
    "DK",
    "DZ",
    "EE",
    "ES",
    "FI",
    "FR",
    "GB",
    "GR",
    "HK",
    "HR",
    "HU",
    "ID",
    "IE",
    "IL",
    "IN",
    "IS",
    "IT",
    "JP",
    "KR",
    "LT",
    "LU",
    "LV",
    "MA",
    "MK",
    "MT",
    "MX",
    "MY",
    "NL",
    "NO",
    "NZ",
    "PE",
    "PH",
    "PL",
    "PT",
    "RO",
    "RS",
    "RU",
    "SA",
    "SE",
    "SG",
    "SI",
    "SK",
    "TH",
    "TR",
    "TW",
    "US",
    "XM",
    "ZA",
]

# ---------------------------------------------------------------------------
# BisPolicyRateFetcher (BIS WS_CBPOL — Central Bank Policy Rates)
# ---------------------------------------------------------------------------

POLICY_RATE_FLOW: str = "BIS,WS_CBPOL,1.0"
POLICY_RATE_KEY_TEMPLATE: str = "M.{areas}"
POLICY_RATE_CONCEPT: str = "CB_POLICY_RATE"

# Annual aggregation: December monthly value preferred; Q4 mean as fallback.

# ---------------------------------------------------------------------------
# BisCreditFetcher (BIS WS_CREDIT_GAP — Credit-to-GDP Ratio and Basel III Gap)
# ---------------------------------------------------------------------------

CREDIT_FLOW: str = "BIS,WS_CREDIT_GAP,1.0"

# Actual credit-to-GDP ratio (CG_DTYPE=A)
CREDIT_KEY_TEMPLATE: str = "Q.{areas}.P.A.A"
CREDIT_CONCEPT: str = "CREDIT_TO_GDP"

# Dimension meaning for CREDIT_KEY_TEMPLATE:
#   Q        = quarterly frequency
#   {areas}  = ISO-2 country codes (e.g. US+DE+JP)
#   P        = private non-financial sector (borrowers)
#   A        = all lenders
#   A/C/B    = CG_DTYPE: A=actual ratio, B=HP trend, C=gap (actual minus trend)

# Basel III credit-to-GDP gap (CG_DTYPE=C = actual ratio minus HP-filtered trend)
CREDIT_GAP_KEY_TEMPLATE: str = "Q.{areas}.P.A.C"
CREDIT_GAP_CONCEPT: str = "CREDIT_GAP"

# Annual aggregation: Q4 value preferred; annual mean as fallback.

# ---------------------------------------------------------------------------
# BisDebtServiceFetcher (BIS WS_DSR — Debt Service Ratios)
# ---------------------------------------------------------------------------

DSR_FLOW: str = "BIS,WS_DSR,1.0"
# Key dims: FREQ · BORROWERS_CTY · DSR_BORROWERS
# DSR_BORROWERS: P=total private non-fin, H=household, C=non-fin corporate
DSR_KEY_TEMPLATE: str = "Q.{areas}.P"
DSR_CONCEPT: str = "DEBT_SERVICE_RATIO"
DSR_HOUSEHOLD_CONCEPT: str = "DSR_HOUSEHOLDS"
DSR_CORPORATE_CONCEPT: str = "DSR_CORPORATES"
DSR_CONCEPT_BORROWER: Dict[str, str] = {
    DSR_CONCEPT: "P",
    DSR_HOUSEHOLD_CONCEPT: "H",
    DSR_CORPORATE_CONCEPT: "C",
}

# Annual aggregation: Q4 value preferred; annual mean as fallback.

# ---------------------------------------------------------------------------
# BisPropertyPriceFetcher (BIS WS_SPP — Residential Property Prices)
# ---------------------------------------------------------------------------

SPP_FLOW: str = "BIS,WS_SPP,1.0"
# Key dims: FREQ · REF_AREA · VALUE · UNIT_MEASURE
# VALUE: R=real (CPI-deflated), N=nominal
# UNIT_MEASURE: 628=index (2010=100), 771=YoY % change
SPP_KEY_TEMPLATE: str = "Q.{areas}.R.628"
SPP_CONCEPT: str = "HOUSE_PRICE_REAL"
SPP_NOMINAL_CONCEPT: str = "HOUSE_PRICE_NOMINAL"
SPP_CONCEPT_VALUE: Dict[str, str] = {
    SPP_CONCEPT: "R",
    SPP_NOMINAL_CONCEPT: "N",
}

# Annual aggregation: Q4 value preferred; annual mean as fallback.

# ---------------------------------------------------------------------------
# BisEerFetcher (BIS WS_EER — Real Effective Exchange Rates)
# ---------------------------------------------------------------------------

EER_FLOW: str = "BIS,WS_EER,1.0"
# Key dims: FREQ · EER_TYPE · EER_BASKET · REF_AREA  (country is LAST dimension)
# EER_TYPE: R=real (CPI-deflated), N=nominal
# EER_BASKET: B=broad (60+ trading partners), N=narrow (27 trading partners)
EER_KEY_TEMPLATE: str = "M.R.B.{areas}"
EER_CONCEPT: str = "REER"
NEER_CONCEPT: str = "NEER"
EER_CONCEPT_TYPE: Dict[str, str] = {EER_CONCEPT: "R", NEER_CONCEPT: "N"}

# Annual aggregation: mean of all available monthly values for each year.

# ============================================================================
# BIS CONCEPT NAMES  (raw columns added to the enriched panel)
# ============================================================================

#: All raw BIS concept column names produced by the BIS fetchers.
BIS_CONCEPTS: List[str] = [
    POLICY_RATE_CONCEPT,  # "CB_POLICY_RATE"
    CREDIT_CONCEPT,  # "CREDIT_TO_GDP"
    CREDIT_GAP_CONCEPT,  # "CREDIT_GAP"
    DSR_CONCEPT,  # "DEBT_SERVICE_RATIO"
    DSR_HOUSEHOLD_CONCEPT,
    DSR_CORPORATE_CONCEPT,
    SPP_CONCEPT,  # "HOUSE_PRICE_REAL"
    SPP_NOMINAL_CONCEPT,
    EER_CONCEPT,  # "REER"
    NEER_CONCEPT,
]

#: BIS concepts that receive HP-filter decomposition.
#: ``CREDIT_GAP`` is already a cyclical deviation (actual minus HP trend), so
#: HP-filtering it again would be double-filtering.  All other BIS series are
#: level-type and get trend/cycle decomposition.
BIS_LEVEL_CONCEPTS: List[str] = [c for c in BIS_CONCEPTS if c != CREDIT_GAP_CONCEPT]

# ============================================================================
# DERIVED COLUMN NAMES
# ============================================================================
# Column names added to the enriched panel by PanelEnricher.
# This config is the single source of truth for naming; computation stays in
# the transformation layer (DerivedIndicators).

BIS_SUFFIX_LAG1: str = "_lag_1"
BIS_SUFFIX_MA5: str = "_ma5"
BIS_SUFFIX_ZSCORE: str = "_z"
BIS_SUFFIX_HP_TREND: str = "_hp_trend"
BIS_SUFFIX_HP_CYCLE: str = "_hp_cycle"

#: All BIS-derived column names added to the enriched panel.
BIS_DERIVED_COLUMNS: List[str] = (
    [f"{c}{BIS_SUFFIX_LAG1}" for c in BIS_CONCEPTS]
    + [f"{c}{BIS_SUFFIX_MA5}" for c in BIS_CONCEPTS]
    + [f"{c}{BIS_SUFFIX_ZSCORE}" for c in BIS_CONCEPTS]
    + [f"{c}{BIS_SUFFIX_HP_TREND}" for c in BIS_LEVEL_CONCEPTS]
    + [f"{c}{BIS_SUFFIX_HP_CYCLE}" for c in BIS_LEVEL_CONCEPTS]
)

# ============================================================================
# CONCEPT ROUTER
# ============================================================================
# Maps each BIS concept name to the ``source_name`` of the fetcher that owns
# it.  ``BisFetcher`` iterates this dict to dispatch each concept to the
# correct sub-fetcher.  Keeping it here makes the wiring
# between concept names and fetcher classes explicit and easy to extend.

from typing import Dict as _Dict  # noqa: E402  (guard against circular at module level)

BIS_CONCEPT_ROUTER: _Dict[str, str] = {
    POLICY_RATE_CONCEPT: "BIS_POLICY_RATE",  # BisPolicyRateFetcher
    CREDIT_CONCEPT: "BIS_CREDIT",  # BisCreditFetcher (ratio)
    CREDIT_GAP_CONCEPT: "BIS_CREDIT",  # BisCreditFetcher (Basel III gap)
    DSR_CONCEPT: "BIS_DSR",  # BisDebtServiceFetcher
    DSR_HOUSEHOLD_CONCEPT: "BIS_DSR",
    DSR_CORPORATE_CONCEPT: "BIS_DSR",
    SPP_CONCEPT: "BIS_SPP",  # BisPropertyPriceFetcher
    SPP_NOMINAL_CONCEPT: "BIS_SPP",
    EER_CONCEPT: "BIS_EER",  # BisEerFetcher
    NEER_CONCEPT: "BIS_EER",
}

BIS_SOURCE_CONFIG = EconomicSourceConfig(
    source_name="BIS",
    dataset_id="BIS_MULTI",
    base_url=BIS_BASE_URL,
    native_frequency="mixed",
    default_concepts=tuple(BIS_CONCEPTS),
    level_concepts=tuple(BIS_LEVEL_CONCEPTS),
    output_concepts=tuple(BIS_CONCEPTS),
    router=BIS_CONCEPT_ROUTER,
    supported_frequencies=("A", "Q"),
    frequency_concepts={
        "A": tuple(BIS_CONCEPTS),
        "Q": tuple(BIS_CONCEPTS),
    },
    aggregation_rules={
        POLICY_RATE_CONCEPT: "last",
        CREDIT_CONCEPT: "last",
        CREDIT_GAP_CONCEPT: "last",
        DSR_CONCEPT: "last",
        SPP_CONCEPT: "last",
        EER_CONCEPT: "mean",
    },
    release_lags={
        POLICY_RATE_CONCEPT: 0,
        CREDIT_CONCEPT: 1,
        CREDIT_GAP_CONCEPT: 1,
        DSR_CONCEPT: 1,
        SPP_CONCEPT: 1,
        EER_CONCEPT: 0,
    },
)
