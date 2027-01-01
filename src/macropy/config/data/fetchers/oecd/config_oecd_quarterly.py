"""OECD quarterly dataflow keys and selector definitions."""

from __future__ import annotations

from typing import Dict, List

# OECD DF_CLI provides these timely business-cycle indicators at a monthly
# frequency.  The quarterly workflow aggregates them to a mean; this keeps the
# native source frequency visible in the fetcher rather than requesting a
# separate, potentially sparse quarterly variant.
OECD_CLI_FLOW: str = "OECD.SDD.STES,DSD_STES@DF_CLI,4.1"
OECD_CLI_MEASURES: List[str] = ["LI", "BCICP", "CCICP"]
OECD_CLI_KEY_SUFFIX: str = ".IX._Z.AA.IX._Z.H"

# KEI raw index series. Retail volume uses total retail trade except motor
# vehicles; car registrations are a monthly activity index and dwelling permits
# are available quarterly. Keep calendar/seasonal adjustment and do not request
# provider growth transformations.
OECD_KEI_FLOW: str = "OECD.SDD.STES,DSD_KEI@DF_KEI,4.0"
OECD_KEI_MEASURE_OUT: Dict[str, str] = {
    "TOVM": "OECD_RETAIL_TRADE_VOLUME",
    "TOCAPA": "OECD_PASSENGER_CAR_REGISTRATIONS_INDEX",
    "NODW": "OECD_DWELLING_PERMITS_INDEX",
    "MANM": "OECD_MONEY_M1_INDEX",
    "MABM": "OECD_MONEY_M3_INDEX",
}
OECD_KEI_QUARTER_END_CONCEPTS = {
    "OECD_MONEY_M1_INDEX",
    "OECD_MONEY_M3_INDEX",
}
OECD_KEI_SERIES: Dict[str, Dict[str, str]] = {
    "TOVM": {
        "frequency": "M",
        "unit": "IX",
        "activity": "G47",
        "adjustment": "Y",
        "transformation": "_Z",
    },
    "TOCAPA": {
        "frequency": "M",
        "unit": "IX",
        "activity": "G45",
        "adjustment": "Y",
        "transformation": "_Z",
    },
    "NODW": {
        "frequency": "Q",
        "unit": "IX",
        "activity": "F41",
        "adjustment": "Y",
        "transformation": "_Z",
    },
    "MANM": {
        "frequency": "M",
        "unit": "IX",
        "activity": "_Z",
        "adjustment": "Y",
        "transformation": "_Z",
        "quarterly_aggregation": "last",
    },
    "MABM": {
        "frequency": "M",
        "unit": "IX",
        "activity": "_Z",
        "adjustment": "Y",
        "transformation": "_Z",
        "quarterly_aggregation": "last",
    },
}
OECD_HOURLY_EARNINGS_FLOW: str = "OECD.SDD.TPS,DSD_EAR@DF_HOU_EAR,1.0"
OECD_HOURLY_EARNINGS_KEY_SUFFIX: str = ".EAR.IX.Y.C.S1"

# OECD Quarterly Sector Accounts. T0801 reports quarterly non-financial
# accounts by sector. Keep gross disposable income/saving and net lending
# scoped to households plus NPISH (S1M), current prices, national currency.
OECD_QSA_FLOW: str = "OECD.SDD.NAD,DSD_NASEC1@DF_QSA,1.1"
OECD_QSA_KEY_SUFFIX: str = ".S1M.S1.C+D.B6G+B8G+B9._Z._Z.XDC.S.V.N.T0801"
OECD_QSA_ENTRY_OUT: Dict[str, str] = {
    "B6G:C": "OECD_QSA_HH_NPISH_DISPOSABLE_INCOME_GROSS_XDC",
    "B8G:C": "OECD_QSA_HH_NPISH_GROSS_SAVING_XDC",
    "B9:D": "OECD_QSA_HH_NPISH_NET_LENDING_XDC",
}

# Separately named OECD GDP validation series; never mapped to IMF NGDP_R.
OECD_QNA_FLOW: str = "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA,1.1"
OECD_QNA_GDP_CONCEPT: str = "OECD_QNA_GDP_REAL_SA_XDC"
OECD_QNA_GDP_KEY_SUFFIX: str = ".S1.S1.B1GQ._Z._Z._Z.XDC.L.N.T0102"

# Quarterly unit labour costs, employment-based. Preserve the OECD 2015-based
# current-price index, seasonally adjusted but not calendar adjusted.
# TRANSFORMATION=_Z is not applicable; CONVERSION_TYPE=NC means not converted.
OECD_ULC_FLOW: str = "OECD.SDD.TPS,DSD_PDB@DF_PDB_ULC_Q,1.0"
OECD_ULC_CONCEPT: str = "OECD_UNIT_LABOUR_COST_INDEX"
OECD_ULC_KEY_SUFFIX: str = ".Q.ULCE._T.IX.V._Z.S.NC"
OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT: str = "OECD_GDP_PER_PERSON_EMPLOYED_INDEX"
OECD_GDP_PER_PERSON_EMPLOYED_KEY_SUFFIX: str = ".Q.GDPEMP._T.IX.Q._Z.S.NC"
OECD_PDB_QUARTERLY_SERIES: Dict[str, Dict[str, str]] = {
    OECD_ULC_CONCEPT: {
        "measure": "ULCE",
        "key_suffix": OECD_ULC_KEY_SUFFIX,
    },
    OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT: {
        "measure": "GDPEMP",
        "key_suffix": OECD_GDP_PER_PERSON_EMPLOYED_KEY_SUFFIX,
    },
}

# Share prices are published monthly in DF_FINMARK.  ``IX`` is required as
# the unit dimension; unlike interest-rate measures, it must not be left
# unspecified in a mixed-measure query.
OECD_SHARE_PRICE_MEASURE: str = "SHARE"
OECD_SHARE_PRICE_UNIT: str = "IX"
OECD_SHARE_PRICE_KEY_SUFFIX: str = ".IX._Z._Z._Z._Z.N"

# OECD Analytical House Price Indicators (quarterly). Keep raw index/ratio
# measures distinct; these are already provider-produced indicators, not
# MacroPy transformations.
OECD_AHPI_FLOW: str = "OECD.ECO.MPD,DSD_AN_HOUSE_PRICES@DF_HOUSE_PRICES,1.0"
OECD_AHPI_MEASURE_OUT: Dict[str, str] = {
    "HPI": "OECD_HOUSE_PRICE_NOMINAL",
    "RHP": "OECD_HOUSE_PRICE_REAL",
    "RPI": "OECD_RENT_PRICE_INDEX",
    "HPI_RPI": "OECD_HOUSE_PRICE_TO_RENT",
    "HPI_YDH": "OECD_HOUSE_PRICE_TO_INCOME",
}
OECD_AHPI_DEFAULT_CONCEPTS: List[str] = list(OECD_AHPI_MEASURE_OUT.values())

__all__ = [
    "OECD_CLI_FLOW",
    "OECD_CLI_MEASURES",
    "OECD_CLI_KEY_SUFFIX",
    "OECD_KEI_FLOW",
    "OECD_KEI_MEASURE_OUT",
    "OECD_KEI_QUARTER_END_CONCEPTS",
    "OECD_KEI_SERIES",
    "OECD_HOURLY_EARNINGS_FLOW",
    "OECD_HOURLY_EARNINGS_KEY_SUFFIX",
    "OECD_QSA_FLOW",
    "OECD_QSA_KEY_SUFFIX",
    "OECD_QSA_ENTRY_OUT",
    "OECD_QNA_FLOW",
    "OECD_QNA_GDP_CONCEPT",
    "OECD_QNA_GDP_KEY_SUFFIX",
    "OECD_ULC_FLOW",
    "OECD_ULC_CONCEPT",
    "OECD_ULC_KEY_SUFFIX",
    "OECD_GDP_PER_PERSON_EMPLOYED_CONCEPT",
    "OECD_GDP_PER_PERSON_EMPLOYED_KEY_SUFFIX",
    "OECD_PDB_QUARTERLY_SERIES",
    "OECD_SHARE_PRICE_MEASURE",
    "OECD_SHARE_PRICE_UNIT",
    "OECD_SHARE_PRICE_KEY_SUFFIX",
    "OECD_AHPI_FLOW",
    "OECD_AHPI_MEASURE_OUT",
    "OECD_AHPI_DEFAULT_CONCEPTS",
]
