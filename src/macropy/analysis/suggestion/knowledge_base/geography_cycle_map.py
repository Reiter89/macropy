"""Geographic allocation knowledge base.

Maps macro cycle divergence signals to regional tilt scores.  The
geography suggestor uses these maps to tilt allocation toward regions
that are earlier in the economic clock and/or have looser financial
conditions relative to global benchmarks.

Regions (MSCI-style)
--------------------
- north_america
- europe_devel
- japan
- asia_pacific_devel
- em_asia
- em_latam
- em_emea

Each entry maps ``(economic_phase, rate_environment, usd_trend)``
to a dict of ``{region: tilt_score}`` where ``usd_trend`` is one of:
``"strengthening"`` | ``"weakening"`` | ``"neutral"``.

Tilt scale: −2 (UW) to +2 (OW).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

_Key = Tuple[str, str, str]  # (economic_phase, rate_environment, usd_trend)
_Tilts = Dict[str, float]

GEOGRAPHY_CYCLE_MAP: Dict[_Key, _Tilts] = {
    # ====================================================================
    # EXPANSION
    # ====================================================================
    ("expansion", "neutral", "neutral"): {
        "north_america": 1.0,
        "europe_devel": 0.5,
        "japan": 0.5,
        "asia_pacific_devel": 0.5,
        "em_asia": 1.0,
        "em_latam": 0.5,
        "em_emea": 0.5,
    },
    ("expansion", "tightening", "strengthening"): {
        # USD strength hurts EM; US relative outperformance
        "north_america": 1.5,
        "europe_devel": 0.0,
        "japan": -0.5,
        "asia_pacific_devel": 0.0,
        "em_asia": -1.0,
        "em_latam": -1.5,
        "em_emea": -1.0,
    },
    ("expansion", "easing", "weakening"): {
        # USD weakness boosts EM and commodities exporters
        "north_america": -0.5,
        "europe_devel": 0.5,
        "japan": 0.5,
        "asia_pacific_devel": 1.0,
        "em_asia": 2.0,
        "em_latam": 1.5,
        "em_emea": 1.0,
    },
    # ====================================================================
    # SLOWDOWN
    # ====================================================================
    ("slowdown", "tightening", "strengthening"): {
        # Late cycle; quality / defensive tilt; developed over EM
        "north_america": 1.0,
        "europe_devel": 0.5,
        "japan": 0.5,
        "asia_pacific_devel": 0.0,
        "em_asia": -1.0,
        "em_latam": -1.5,
        "em_emea": -1.5,
    },
    ("slowdown", "neutral", "neutral"): {
        "north_america": 0.5,
        "europe_devel": 0.0,
        "japan": 0.5,
        "asia_pacific_devel": 0.0,
        "em_asia": 0.0,
        "em_latam": -0.5,
        "em_emea": -0.5,
    },
    # ====================================================================
    # CONTRACTION
    # ====================================================================
    ("contraction", "neutral", "strengthening"): {
        # Risk-off; quality countries; USD safe haven
        "north_america": 1.5,
        "europe_devel": 0.0,
        "japan": 1.0,  # JPY safe-haven
        "asia_pacific_devel": 0.0,
        "em_asia": -1.5,
        "em_latam": -2.0,
        "em_emea": -1.5,
    },
    ("contraction", "easing", "weakening"): {
        # Easing + weaker USD begins to support EM outlook
        "north_america": 0.0,
        "europe_devel": 0.5,
        "japan": 0.5,
        "asia_pacific_devel": 0.5,
        "em_asia": 0.5,
        "em_latam": -0.5,
        "em_emea": -0.5,
    },
    ("contraction", "easing", "neutral"): {
        "north_america": 0.5,
        "europe_devel": 0.0,
        "japan": 0.5,
        "asia_pacific_devel": 0.0,
        "em_asia": 0.0,
        "em_latam": -1.0,
        "em_emea": -1.0,
    },
    # ====================================================================
    # RECOVERY
    # ====================================================================
    ("recovery", "easing", "weakening"): {
        # Best EM entry: easing rates + weakening USD
        "north_america": 0.0,
        "europe_devel": 0.5,
        "japan": 0.0,
        "asia_pacific_devel": 1.0,
        "em_asia": 2.0,
        "em_latam": 1.5,
        "em_emea": 1.0,
    },
    ("recovery", "neutral", "neutral"): {
        "north_america": 0.5,
        "europe_devel": 0.5,
        "japan": 0.5,
        "asia_pacific_devel": 0.5,
        "em_asia": 1.0,
        "em_latam": 0.5,
        "em_emea": 0.5,
    },
    ("recovery", "tightening", "strengthening"): {
        "north_america": 1.0,
        "europe_devel": 0.0,
        "japan": 0.0,
        "asia_pacific_devel": 0.0,
        "em_asia": -0.5,
        "em_latam": -1.0,
        "em_emea": -1.0,
    },
    # ====================================================================
    # Neutral fallback
    # ====================================================================
    ("neutral", "neutral", "neutral"): {
        "north_america": 0.0,
        "europe_devel": 0.0,
        "japan": 0.0,
        "asia_pacific_devel": 0.0,
        "em_asia": 0.0,
        "em_latam": 0.0,
        "em_emea": 0.0,
    },
}


# ---------------------------------------------------------------------------
# Country → region mapping (ISO-2 → MSCI region key)
# ---------------------------------------------------------------------------

GEO_COUNTRY_MAP: Dict[str, str] = {
    # North America
    "US": "north_america",
    "CA": "north_america",
    "MX": "em_latam",
    # Developed Europe
    "DE": "europe_devel",
    "FR": "europe_devel",
    "GB": "europe_devel",
    "IT": "europe_devel",
    "ES": "europe_devel",
    "NL": "europe_devel",
    "CH": "europe_devel",
    "SE": "europe_devel",
    "NO": "europe_devel",
    "DK": "europe_devel",
    "FI": "europe_devel",
    "AT": "europe_devel",
    "BE": "europe_devel",
    "IE": "europe_devel",
    "PT": "europe_devel",
    # Japan
    "JP": "japan",
    # Asia Pacific Developed
    "AU": "asia_pacific_devel",
    "NZ": "asia_pacific_devel",
    "HK": "asia_pacific_devel",
    "SG": "asia_pacific_devel",
    # EM Asia
    "CN": "em_asia",
    "KR": "em_asia",
    "TW": "em_asia",
    "IN": "em_asia",
    "ID": "em_asia",
    "MY": "em_asia",
    "TH": "em_asia",
    "PH": "em_asia",
    "VN": "em_asia",
    # EM LatAm
    "BR": "em_latam",
    "CL": "em_latam",
    "CO": "em_latam",
    "PE": "em_latam",
    "AR": "em_latam",
    # EM EMEA
    "RU": "em_emea",
    "ZA": "em_emea",
    "TR": "em_emea",
    "PL": "em_emea",
    "HU": "em_emea",
    "CZ": "em_emea",
    "RO": "em_emea",
    "EG": "em_emea",
    "SA": "em_emea",
    "AE": "em_emea",
    "IL": "em_emea",
    "GR": "em_emea",
}

# Convenience reverse lookup: region → list of country codes
GEO_REGION_COUNTRIES: Dict[str, List[str]] = {}
for _iso2, _region in GEO_COUNTRY_MAP.items():
    GEO_REGION_COUNTRIES.setdefault(_region, []).append(_iso2)
