"""Configuration for OECD DF_FINMARK interest rate data + IMF DataMapper supplement.

``OecdFetcher`` fetches annual government bond yields and money market rates
from the OECD DF_FINMARK SDMX dataset (~42 member countries).  For non-OECD
countries the IMF DataMapper ``rltir`` indicator provides real long-term yields
as a direct supplement.

Sources
-------
* **OECD DF_FINMARK** (``sdmx.oecd.org``) — IRLT (10-yr gov bond yield) and
  IR3TIB (3-month interbank rate).  Annual, 1990-present, ~42 countries.

* **IMF DataMapper** (``www.imf.org/external/datamapper/api/v1``) — ``rltir``
  (Real Long-Term Interest Rate from the Fiscal Policy & Planning dataset).
  Annual, ~62 countries, up to the previous calendar year.  Used only for
  countries not covered by OECD DF_FINMARK.

Output columns
--------------
* ``GOV_BOND_YIELD_LT``  — nominal 10-yr government bond yield (% p.a.)
* ``MONEY_MARKET_RATE``  — 3-month interbank / money market rate (% p.a.)
* ``REAL_YIELD_LT``      — real LT yield (% p.a.), DataMapper non-OECD only;
                            for OECD countries derived by
                            ``DerivedIndicators.add_yield_signals()``.

Coverage tiers
--------------
Coverage quality for IRLT (10-yr gov bond yield) across OECD members:

* **Tier 1** — Reliable continuous IRLT data from at least the 1990s.
  Covers G7 and most OECD members (~30 countries).
* **Tier 2** — IRLT present but data may start after 1995 or maturity
  differs from 10Y.  Covers major EM economies with OECD membership.
* **Tier 3** — Not in OECD DF_FINMARK.  Falls back to DataMapper ``rltir``
  for real yield; nominal rates are absent.
"""

from __future__ import annotations

from typing import Dict, List

from macropy.config.data.config_source_metadata import EconomicSourceConfig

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

# OECD DF_CLI provides these timely business-cycle indicators at a monthly
# frequency.  The quarterly workflow aggregates them to a mean; this keeps the
# native source frequency visible in the fetcher rather than requesting a
# separate, potentially sparse quarterly variant.
OECD_CLI_FLOW: str = "OECD.SDD.STES,DSD_STES@DF_CLI,4.1"
OECD_CLI_MEASURES: List[str] = ["LI", "BCICP", "CCICP"]
OECD_CLI_KEY_SUFFIX: str = "...AA...H"

# Share prices are published monthly in DF_FINMARK.  ``IX`` is required as
# the unit dimension; unlike interest-rate measures, it must not be left
# unspecified in a mixed-measure query.
OECD_SHARE_PRICE_MEASURE: str = "SHARE"
OECD_SHARE_PRICE_UNIT: str = "IX"

# ============================================================================
# COUNTRY CODE CONVERSION  (OECD and DataMapper use ISO-3; pipeline uses ISO-2)
# ============================================================================

#: ISO-3166 alpha-2 → alpha-3 conversion (broad; covers all countries we may
#: encounter in OECD responses or DataMapper payloads).
ISO2_TO_ISO3: Dict[str, str] = {
    "AU": "AUS",
    "AT": "AUT",
    "BE": "BEL",
    "CA": "CAN",
    "CL": "CHL",
    "CO": "COL",
    "CZ": "CZE",
    "DK": "DNK",
    "EE": "EST",
    "FI": "FIN",
    "FR": "FRA",
    "DE": "DEU",
    "GR": "GRC",
    "HU": "HUN",
    "IS": "ISL",
    "IE": "IRL",
    "IL": "ISR",
    "IT": "ITA",
    "JP": "JPN",
    "KR": "KOR",
    "LV": "LVA",
    "LT": "LTU",
    "LU": "LUX",
    "MX": "MEX",
    "NL": "NLD",
    "NZ": "NZL",
    "NO": "NOR",
    "PL": "POL",
    "PT": "PRT",
    "SK": "SVK",
    "SI": "SVN",
    "ES": "ESP",
    "SE": "SWE",
    "CH": "CHE",
    "TR": "TUR",
    "GB": "GBR",
    "US": "USA",
    # Non-OECD countries — ISO conversion only (not fetched from DF_FINMARK)
    "BR": "BRA",
    "CN": "CHN",
    "IN": "IND",
    "ID": "IDN",
    "RU": "RUS",
    "ZA": "ZAF",
    "AR": "ARG",
    "SA": "SAU",
    "SG": "SGP",
    "HK": "HKG",
    "TH": "THA",
    "MY": "MYS",
    "PH": "PHL",
    "NG": "NGA",
    "EG": "EGY",
    "MA": "MAR",
    "UA": "UKR",
    "VN": "VNM",
    "PK": "PAK",
    "BD": "BGD",
    "PE": "PER",
    "RO": "ROU",
    "RS": "SRB",
    "BG": "BGR",
    "HR": "HRV",
}

#: Reverse mapping: ISO-3 → ISO-2.
ISO3_TO_ISO2: Dict[str, str] = {v: k for k, v in ISO2_TO_ISO3.items()}

#: OECD **member** countries — these are fetched from DF_FINMARK.
#: Non-OECD countries (CN, IN, BR, etc.) fall back to DataMapper for
#: real yields only.  This set matches the 38 OECD members as of 2024.
OECD_AREAS: frozenset = frozenset(
    [
        "AU",
        "AT",
        "BE",
        "CA",
        "CL",
        "CO",
        "CR",
        "CZ",
        "DK",
        "EE",
        "FI",
        "FR",
        "DE",
        "GR",
        "HU",
        "IS",
        "IE",
        "IL",
        "IT",
        "JP",
        "KR",
        "LV",
        "LT",
        "LU",
        "MX",
        "NL",
        "NZ",
        "NO",
        "PL",
        "PT",
        "SK",
        "SI",
        "ES",
        "SE",
        "CH",
        "TR",
        "GB",
        "US",
    ]
)

# ============================================================================
# COVERAGE TIERS
# ============================================================================

#: Tier 1 — continuous IRLT data from at least the 1990s.
OECD_TIER1_AREAS: List[str] = [
    "US",
    "GB",
    "DE",
    "FR",
    "JP",
    "CA",
    "IT",
    "AU",
    "NZ",
    "SE",
    "NO",
    "DK",
    "CH",
    "NL",
    "BE",
    "AT",
    "ES",
    "PT",
    "FI",
    "IE",
    "GR",
    "KR",
    "SG",
    "HK",
    "IL",
    "CZ",
    "HU",
    "PL",
    "SK",
    "SI",
    "EE",
    "LV",
    "LT",
]

#: Tier 2 — IRLT present but data depth or maturity may differ.
OECD_TIER2_AREAS: List[str] = [
    "BR",
    "MX",
    "ZA",
    "IN",
    "CN",
    "TR",
    "ID",
    "MY",
    "TH",
    "PH",
    "AR",
    "CL",
    "CO",
    "PE",
    "RO",
    "RS",
    "BG",
    "HR",
    "UA",
    "EG",
    "NG",
    "PK",
    "VN",
    "BD",
    "MA",
]

#: Tier 3 — not in OECD DF_FINMARK; only DataMapper rltir available.
OECD_COVERAGE_TIER: Dict[str, int] = {
    **{c: 1 for c in OECD_TIER1_AREAS},
    **{c: 2 for c in OECD_TIER2_AREAS},
}


def get_coverage_tier(iso2: str) -> int:
    """Return the OECD coverage tier for an ISO-2 country code (1, 2, or 3)."""
    return OECD_COVERAGE_TIER.get(iso2.upper(), 3)


# ============================================================================
# CONCEPT LISTS  (parallel to BIS_CONCEPTS / BIS_LEVEL_CONCEPTS)
# ============================================================================

#: Raw output columns returned by ``OecdFetcher.fetch()``.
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
]

OECD_OUTPUT_CONCEPTS: List[str] = list(
    dict.fromkeys(OECD_DEFAULT_OUT_CONCEPTS + OECD_QUARTERLY_OUT_CONCEPTS)
)

#: Columns that are price levels and receive HP decomposition.
OECD_LEVEL_CONCEPTS: List[str] = [
    "GOV_BOND_YIELD_LT",
    "MONEY_MARKET_RATE",
    "REAL_YIELD_LT",
    "OECD_CLI",
    "BUSINESS_CONFIDENCE",
    "CONSUMER_CONFIDENCE",
    "SHARE_PRICE_INDEX",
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
        **{concept: "mean" for concept in OECD_OUTPUT_CONCEPTS},
        "SHARE_PRICE_INDEX": "last",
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
    },
)
