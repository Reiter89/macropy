"""OECD country codes, area coverage, and coverage tiers."""

from __future__ import annotations

from typing import Dict, List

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
    **dict.fromkeys(OECD_TIER1_AREAS, 1),
    **dict.fromkeys(OECD_TIER2_AREAS, 2),
}


def get_coverage_tier(iso2: str) -> int:
    """Return the OECD coverage tier for an ISO-2 country code (1, 2, or 3)."""
    return OECD_COVERAGE_TIER.get(iso2.upper(), 3)


# ============================================================================
