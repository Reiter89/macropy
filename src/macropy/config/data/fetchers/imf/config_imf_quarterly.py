"""Configuration for quarterly IMF topical SDMX dataflows.

The mappings deliberately include complete dataset-specific keys. They are
kept separate from WEO because topical dataflows do not share WEO's DSD.
Mappings should only be promoted here after being verified in the IMF
Structure Browser notebook or against the live dataflow structure.
"""

from __future__ import annotations

from typing import Any, Dict, List

from macropy.config.data.config_source_metadata import EconomicSourceConfig

IMF_QUARTERLY_BASE_URL = "https://api.imf.org/external/sdmx/3.0"
IMF_QUARTERLY_AGENCY = "IMF.STA"
IMF_QUARTERLY_FREQUENCY = "Q"

# ``key`` follows the dimension order of the named dataflow. ``{area}`` is
# replaced with the requested IMF area code. Output names are canonical
# MacroPy concepts, not assertions of exact WEO methodological equivalence.
IMF_QUARTERLY_SERIES: Dict[str, Dict[str, Any]] = {
    "NGDP": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.V.SA.XDC.Q",
        "kind": "flow",
        "seasonal_adjustment": "SA",
        "processing": "officially seasonally adjusted",
    },
    "NGDP_NSA": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.V.NSA.XDC.Q",
        "kind": "flow",
        "seasonal_adjustment": "NSA",
        "processing": "reported, not seasonally adjusted",
    },
    "NGDP_R": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.Q.SA.XDC.Q",
        "kind": "flow",
        "seasonal_adjustment": "SA",
        "processing": "official constant-price, seasonally adjusted real GDP",
    },
    "NGDP_R_NSA": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.Q.NSA.XDC.Q",
        "kind": "flow",
        "seasonal_adjustment": "NSA",
        "processing": "reported constant-price, not seasonally adjusted real GDP",
    },
    "LUR": {
        "flow": "LS",
        "key": "{area}.U.PT.Q",
        "kind": "rate",
        "processing": "reported unemployment rate",
    },
    "LE": {
        "flow": "LS",
        "key": "{area}.E.PE.Q",
        "kind": "level",
        "processing": "reported employed persons",
    },
    "PCPI": {"flow": "CPI", "key": "{area}.CPI._T.IX.Q", "kind": "index"},
    "PPI_YOY": {"flow": "PPI", "key": "{area}.PPI.YOY_PCH_PT.Q", "kind": "rate"},
    "PRODUCTION_INDEX": {"flow": "PI", "key": "{area}.IND.SA_IX.Q", "kind": "index"},
    "MG": {"flow": "ITG", "key": "{area}.MG.CIF_XDC.Q", "kind": "flow"},
    "XG": {"flow": "ITG", "key": "{area}.XG.FOB_XDC.Q", "kind": "flow"},
    "GGR": {
        "flow": "QGFS",
        "key": "{area}.SOO.S13.G1_T_XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "processing": "general government revenue",
    },
    "GGX": {
        "flow": "QGFS",
        "key": "{area}.SOO.S13.G2M_T_XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "processing": "general government expenditure",
    },
    "GGXCNL": {
        "flow": "QGFS",
        "key": "{area}.SOO.S13.GNLB_T_XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "processing": "general government net lending",
    },
    "GG_DEBT_GROSS_XDC": {
        "flow": "QGFS",
        "key": "{area}.BS.S13.G63GMV_L_SP_XDC.Q",
        "kind": "stock",
        "unit": "domestic_currency",
        "processing": "general government gross debt at market value",
    },
    "BCA_USD": {
        "flow": "BOP",
        "key": "{area}.NETCD_T.CAB.USD.Q",
        "kind": "flow",
        "unit": "USD",
        "processing": "current account, credits less debits",
    },
    "REER_IX": {
        "flow": "EER",
        "key": "{area}.REER_IX_RY2010_ACW_RCPI.Q",
        "kind": "index",
        "unit": "index_2010_100",
        "processing": "CPI-adjusted real effective exchange rate",
    },
    "FX_XDC_USD": {
        "flow": "ER",
        "key": "{area}.XDC_USD.PA_RT.Q",
        "kind": "rate",
        "unit": "domestic_currency_per_usd",
        "processing": "period average",
    },
}

_COMMODITIES: List[str] = [
    "POILBRE",
    "POILDUB",
    "POILWTI",
    "POILAPSP",
    "PNGASEU",
    "PNGASJP",
    "PNGASUS",
    "PCOALAU",
    "PCOALSA",
    "PCOPP",
    "PALUM",
    "PNICK",
    "PZINC",
    "PLEAD",
    "PMAIZMT",
    "PWHEAMT",
    "PSOYB",
    "PPOIL",
    "PCOCO",
]
for _concept in _COMMODITIES:
    IMF_QUARTERLY_SERIES[_concept] = {
        "flow": "PCPS",
        "agency": "IMF.RES",
        "key": f"G001.{_concept}.INDEX.Q",
        "kind": "index",
        "global": True,
    }

IMF_QUARTERLY_CATEGORIES: Dict[str, List[str]] = {
    "output": ["NGDP", "NGDP_NSA", "NGDP_R", "NGDP_R_NSA", "PRODUCTION_INDEX"],
    "prices": ["PCPI", "PPI_YOY"],
    "labour": ["LUR", "LE"],
    "trade": ["MG", "XG"],
    "fiscal": ["GGR", "GGX", "GGXCNL", "GG_DEBT_GROSS_XDC"],
    "external": ["BCA_USD"],
    "exchange_rates": ["REER_IX", "FX_XDC_USD"],
    "commodities": list(_COMMODITIES),
}

IMF_QUARTERLY_DEFAULT_CONCEPTS: List[str] = [
    "NGDP",
    "NGDP_NSA",
    "NGDP_R",
    "PCPI",
    "LUR",
    "PRODUCTION_INDEX",
    "MG",
    "XG",
    "GGR",
    "GGX",
    "GGXCNL",
    "BCA_USD",
    "REER_IX",
    "FX_XDC_USD",
    "POILBRE",
    "PCOPP",
]

IMF_QUARTERLY_AGGREGATION_RULES: Dict[str, str] = {
    concept: ("sum" if spec["kind"] == "flow" else "mean")
    for concept, spec in IMF_QUARTERLY_SERIES.items()
}

IMF_QUARTERLY_RELEASE_LAGS: Dict[str, int] = {
    "NGDP": 1,
    "NGDP_NSA": 1,
    "NGDP_R": 1,
    "NGDP_R_NSA": 1,
    "PCPI": 1,
    "PPI_YOY": 1,
    "PRODUCTION_INDEX": 1,
    "LUR": 1,
    "LE": 1,
    "MG": 1,
    "XG": 1,
    "GGR": 2,
    "GGX": 2,
    "GGXCNL": 2,
    "GG_DEBT_GROSS_XDC": 2,
    "BCA_USD": 1,
    "REER_IX": 0,
    "FX_XDC_USD": 0,
    "BCA_NGDP_PCT": 1,
    "REER_YOY_PCH": 0,
    "NGDP_QOQ_PCH": 1,
    "NGDP_YOY_PCH": 1,
    "NGDP_R_QOQ_PCH": 1,
    "NGDP_R_YOY_PCH": 1,
    "PCPI_QOQ_PCH": 1,
    "PCPI_YOY_PCH": 1,
}

IMF_QUARTERLY_SOURCE_CONFIG = EconomicSourceConfig(
    source_name="IMF_QUARTERLY",
    dataset_id="IMF_TOPICAL",
    base_url=IMF_QUARTERLY_BASE_URL,
    native_frequency="Q",
    default_concepts=tuple(IMF_QUARTERLY_DEFAULT_CONCEPTS),
    output_concepts=tuple(IMF_QUARTERLY_DEFAULT_CONCEPTS),
    router={code: str(spec["flow"]) for code, spec in IMF_QUARTERLY_SERIES.items()},
    supported_frequencies=("Q",),
    frequency_concepts={"Q": tuple(IMF_QUARTERLY_DEFAULT_CONCEPTS)},
    aggregation_rules=IMF_QUARTERLY_AGGREGATION_RULES,
    release_lags=IMF_QUARTERLY_RELEASE_LAGS,
)

__all__ = [
    "IMF_QUARTERLY_BASE_URL",
    "IMF_QUARTERLY_AGENCY",
    "IMF_QUARTERLY_FREQUENCY",
    "IMF_QUARTERLY_SERIES",
    "IMF_QUARTERLY_CATEGORIES",
    "IMF_QUARTERLY_DEFAULT_CONCEPTS",
    "IMF_QUARTERLY_AGGREGATION_RULES",
    "IMF_QUARTERLY_RELEASE_LAGS",
    "IMF_QUARTERLY_SOURCE_CONFIG",
]
