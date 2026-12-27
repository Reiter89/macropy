"""Configuration for IMF economic data via SDMX.

This module contains all configurable parameters for fetching and analysing
IMF data from the IMF Data Services SDMX API.

Important notes
---------------
* IMF is an **annual** dataset.  The only valid frequency is ``"A"``.
* Dimension names are IMF-specific and differ from other IMF datasets.
  Call ``ImfAnnualFetcher.get_dimensions()`` to inspect the live DSD and verify or
  update the constants below if the upstream definition changes.
* Country codes follow the IMF REF_AREA codelist (ISO alpha-2 or IMF-specific
  codes).  Use ``ImfAnnualFetcher.get_countries()`` to enumerate valid codes.
* ``IMF_ALL_INDICATORS`` contains the full set of published IMF concept codes.
  ``IMF_INDICATOR_CATEGORIES`` groups them by economic domain for modelling.
"""

from typing import Any, Dict, List

from macropy.config.data.config_source_metadata import EconomicSourceConfig

# ============================================================================
# SDMX SOURCE / DATASET
# ============================================================================

#: SDMX source registered in the sdmx-python library for the IMF Data Services
#: REST API.  ``sdmx.Client(IMF_SOURCE_ID)`` creates the connection.
IMF_SOURCE_ID: str = "IMF_DATA"

#: Upstream IMF SDMX dataflow identifier.
IMF_DATASET_ID: str = "WEO"

# ============================================================================
# FREQUENCY
# ============================================================================

#: IMF data frequency — always Annual.  Do not change.
IMF_DEFAULT_FREQUENCY: str = "A"

# ============================================================================
# QUERY PRESETS
# ============================================================================

#: Default params for a standard query (history from 1980 onward).
IMF_DEFAULT_PARAMS: Dict[str, Any] = {
    "startPeriod": "1980",
}

#: Maximum number of CONCEPT codes per SDMX request to the IMF API.
#: Increase only if the IMF lifts the per-request limit.
IMF_BATCH_SIZE: int = 20

#: Number of years before the current year at which IMF data transitions from
#: actuals to IMF projections.  E.g. 1 → current_year - 1 onwards = forecast.
IMF_FORECAST_LAG: int = 1

# ============================================================================
# FULL INDICATOR (CONCEPT) MAPPING
# ============================================================================
# Keys are the SDMX CONCEPT codes used in the IMF DSD.
# Values are the human-readable labels from the IMF documentation.
# Source: IMF Methodological Notes and SDMX DSD for the IMF dataset.

IMF_ALL_INDICATORS: Dict[str, str] = {
    # ------------------------------------------------------------------
    # Output and Growth — GDP levels and variants
    # ------------------------------------------------------------------
    "NGDP": "GDP, current prices (national currency, bn)",
    "NGDPD": "GDP, current prices (USD bn)",
    "PPPGDP": "GDP, current prices (PPP, intl dollars bn)",
    "NGDP_R": "GDP, constant prices (national currency, bn)",
    "NGDP_RPCH": "GDP, constant prices, % change",
    "NGDP_D": "GDP deflator (index)",
    "NGDP_FY": "GDP, current prices, fiscal year (national currency, bn)",
    "NGDPRPC": "GDP per capita, constant prices (national currency)",
    "NGDPPC": "GDP per capita, current prices (national currency)",
    "NGDPDPC": "GDP per capita, current prices (USD)",
    "NGDPRPPPPC": "GDP per capita, constant prices (PPP, intl dollars)",
    "PPPPC": "GDP per capita, current prices (PPP, intl dollars)",
    "PPPSH": "GDP share of world total (PPP, %)",
    "PPPEX": "Implied PPP conversion rate (national currency per intl dollar)",
    # ------------------------------------------------------------------
    # Output gap / potential
    # ------------------------------------------------------------------
    "NGAP_NPGDP": "Output gap (% of potential GDP)",
    # ------------------------------------------------------------------
    # Investment and Savings
    # ------------------------------------------------------------------
    "NID_NGDP": "Total gross capital formation (% of GDP)",
    "NGSD_NGDP": "Gross national savings (% of GDP)",
    # ------------------------------------------------------------------
    # Prices / Inflation
    # ------------------------------------------------------------------
    "PCPI": "CPI, period average (index, 2017=100)",
    "PCPIPCH": "CPI inflation, period average (%)",
    "PCPIE": "CPI, end of period (index)",
    "PCPIEPCH": "CPI inflation, end of period (%)",
    # ------------------------------------------------------------------
    # Labour Market
    # ------------------------------------------------------------------
    "LUR": "Unemployment rate (% of labour force)",
    "LE": "Employed persons (millions; index for aggregates)",
    "LP": "Population (millions; index for aggregates)",
    # ------------------------------------------------------------------
    # Fiscal — revenue and expenditure
    # ------------------------------------------------------------------
    "GGR": "General government revenue (national currency, bn)",
    "GGR_NGDP": "General government revenue (% of GDP)",
    "GGX": "General government total expenditure (national currency, bn)",
    "GGX_NGDP": "General government total expenditure (% of GDP)",
    # Fiscal — balances
    "GGXCNL": "General government net lending/borrowing (national currency, bn)",
    "GGXCNL_NGDP": "General government net lending/borrowing (% of GDP)",
    "GGXONLB": "General government primary net lending/borrowing (national currency, bn)",
    "GGXONLB_NGDP": "General government primary net lending/borrowing (% of GDP)",
    "GGSB": "General government structural balance (national currency, bn)",
    "GGSB_NPGDP": "General government structural balance (% of potential GDP)",
    # Fiscal — debt stocks
    "GGXWDN": "General government net debt (national currency, bn)",
    "GGXWDN_NGDP": "General government net debt (% of GDP)",
    "GGXWDG": "General government gross debt (national currency, bn)",
    "GGXWDG_NGDP": "General government gross debt (% of GDP)",
    # ------------------------------------------------------------------
    # External Sector — current account
    # ------------------------------------------------------------------
    "BCA": "Current account balance (USD bn)",
    "BCA_NGDPD": "Current account balance (% of GDP)",
    # ------------------------------------------------------------------
    # Trade — volumes
    # ------------------------------------------------------------------
    "TX_RPCH": "Export volume, goods and services, % change",
    "TXG_RPCH": "Export volume, goods only, % change",
    "TM_RPCH": "Import volume, goods and services, % change",
    "TMG_RPCH": "Import volume, goods only, % change",
    # ------------------------------------------------------------------
    # Trade — aggregate values and terms of trade
    # ------------------------------------------------------------------
    "BX": "Exports of goods and services (USD bn)",
    "BM": "Imports of goods and services (USD bn)",
    "TRADEPCH": "Trade of goods and services, volume, % change",
    "TTPCH": "Terms of trade of goods and services, % change",
    "TTTPCH": "Terms of trade of goods, % change",
    "TXGM_D": "Exports of manufactures, price deflator, index (FOB)",
    "TXGM_DPCH": "Exports of manufactures, price deflator, % change (FOB)",
    # ------------------------------------------------------------------
    # GDP supplemental
    # ------------------------------------------------------------------
    "NGDP_RPCHMK": "GDP, constant prices, % change (market exchange rate basis)",
    # ------------------------------------------------------------------
    # Financial Account (Balance of Payments)
    # ------------------------------------------------------------------
    "BF": "Financial account balance, net assets minus liabilities (USD bn)",
    "BFD": "Direct investment, net assets minus liabilities (USD bn)",
    "BFP": "Portfolio investment, net assets minus liabilities (USD bn)",
    "BFO": "Other investment, net assets minus liabilities (USD bn)",
    "BFF": "Financial derivatives and employee stock options, net (USD bn)",
    "BFRA": "Change in reserve assets, net assets minus liabilities (USD bn)",
    # ------------------------------------------------------------------
    # External Debt
    # ------------------------------------------------------------------
    "D": "External debt, total (USD bn)",
    "D_BX": "External debt (% of exports of goods and services)",
    "D_NGDPD": "External debt (% of GDP)",
    "DS": "External debt: total debt service (USD bn)",
    "DS_BX": "External debt: total debt service (% of exports)",
    "DS_NGDPD": "External debt: total debt service (% of GDP)",
    "DSI": "External debt: total debt service, interest (USD bn)",
    "DSI_BX": "External debt: total debt service, interest (% of exports)",
    "DSI_NGDPD": "External debt: total debt service, interest (% of GDP)",
    "DSP": "External debt: total debt service, amortisation (USD bn)",
    "DSP_BX": "External debt: total debt service, amortisation (% of exports)",
    "DSP_NGDPD": "External debt: total debt service, amortisation (% of GDP)",
    # ------------------------------------------------------------------
    # Commodity Prices — composite indices
    # ------------------------------------------------------------------
    "PALLFNFW": "All commodities, commodity price index",
    "PNRGW": "Energy, commodity price index",
    "PNFUELW": "Non-fuel, commodity price index",
    "PFOODW": "Food, commodity price index",
    "PFANDBW": "Food and beverage, commodity price index",
    "PCEREW": "Cereal, commodity price index",
    "PBEVEW": "Beverages, commodity price index",
    "PMETAW": "Metal, commodity price index",
    "PRAWMW": "Agricultural raw materials, commodity price index",
    "PTIMBW": "Timber, commodity price index",
    "PHARDW": "Hardwood, commodity price index",
    "PSOFTW": "Softwood, commodity price index",
    "PMEATW": "Meat, commodity price index",
    "PCOFFW": "Coffee, commodity price index",
    "PSUGAW": "Sugar, commodity price index",
    "PVOILW": "Vegetable oil, commodity price index",
    "PINDUW": "Industrial materials, commodity price index",
    "PSEAFW": "Seafood, commodity price index",
    "PCOALW": "Coal, commodity price index",
    "PNGASW": "Natural gas, commodity price index",
    "POILAPSPW": "APSP crude oil, commodity price index",
    "PWOOLW": "Wool, commodity price index",
    # ------------------------------------------------------------------
    # Commodity Prices — individual items (energy)
    # ------------------------------------------------------------------
    "POILAPSP": "APSP crude oil (USD/barrel)",
    "POILBRE": "Brent crude oil (USD/barrel)",
    "POILDUB": "Dubai crude oil (USD/barrel)",
    "POILWTI": "WTI crude oil (USD/barrel)",
    "PNGASEU": "Natural gas, EU (USD/mmBtu)",
    "PNGASJP": "LNG, Asia (USD/mmBtu)",
    "PNGASUS": "Natural gas, US Henry Hub (USD/mmBtu)",
    "PCOALAU": "Coal, Australia (USD/metric tonne)",
    "PCOALSA": "Coal, South Africa (USD/metric tonne)",
    # ------------------------------------------------------------------
    # Commodity Prices — individual items (metals)
    # ------------------------------------------------------------------
    "PCOPP": "Copper (USD/metric tonne)",
    "PALUM": "Aluminium (USD/metric tonne)",
    "PNICK": "Nickel (USD/metric tonne)",
    "PZINC": "Zinc (USD/metric tonne)",
    "PLEAD": "Lead (USD/metric tonne)",
    "PTIN": "Tin (USD/metric tonne)",
    "PIORECR": "Iron ore (USD/metric tonne)",
    "PURAN": "Uranium (USD/pound)",
    # ------------------------------------------------------------------
    # Commodity Prices — individual items (food and agricultural)
    # ------------------------------------------------------------------
    "PMAIZMT": "Corn/maize (USD/metric tonne)",
    "PWHEAMT": "Wheat (USD/metric tonne)",
    "PRICENPQ": "Rice, Thailand (USD/metric tonne)",
    "PSOIL": "Soybean oil (USD/metric tonne)",
    "PSOYB": "Soybeans (USD/metric tonne)",
    "PSMEA": "Soybean meal (USD/metric tonne)",
    "PPOIL": "Palm oil (USD/metric tonne)",
    "POLVOIL": "Olive oil (USD/metric tonne)",
    "PROIL": "Rapeseed oil (USD/metric tonne)",
    "PSUNO": "Sunflower oil (USD/metric tonne)",
    "PBARL": "Barley (USD/metric tonne)",
    "PGNUTS": "Groundnuts (USD/metric tonne)",
    "PCOCO": "Cocoa (USD/metric tonne)",
    "PTEA": "Tea, Kenyan (US cents/kg)",
    "PCOFFOTM": "Coffee, other mild Arabica (US cents/pound)",
    "PCOFFROB": "Coffee, Robustas (US cents/pound)",
    "PSUGAISA": "Sugar, No. 11, world (US cents/pound)",
    "PSUGAUSA": "Sugar, No. 16, US import (US cents/pound)",
    "PBANSOP": "Bananas (USD/metric tonne)",
    "PORANG": "Oranges (USD/metric tonne)",
    "PBEEF": "Beef (US cents/pound)",
    "PLAMB": "Lamb (US cents/pound)",
    "PPORK": "Swine/pork (US cents/pound)",
    "PPOULT": "Poultry (US cents/pound)",
    "PHIDE": "Hides (US cents/pound)",
    "PRUBB": "Rubber (US cents/pound)",
    "PCOTTIND": "Cotton (US cents/pound)",
    "PWOOLC": "Wool, coarse (US cents/kg)",
    "PWOOLF": "Wool, fine (US cents/kg)",
    "PLOGORE": "Soft logs, export price (USD/cubic metre)",
    "PLOGSK": "Hard logs, Japan import price (USD/cubic metre)",
    "PSAWMAL": "Hard sawnwood, Dark Red Meranti (USD/cubic metre)",
    "PSAWORE": "Soft sawnwood, export price (USD/cubic metre)",
    "PFISH": "Fishmeal (USD/metric tonne)",
    "PSALM": "Fish, export price (USD/kg)",
    "PSHRI": "Shrimp (USD/kg)",
}

# ============================================================================
# INDICATOR CATEGORIES  (for modelling / feature selection)
# ============================================================================

IMF_INDICATOR_CATEGORIES: Dict[str, List[str]] = {
    "output": [
        "NGDP",
        "NGDPD",
        "PPPGDP",
        "NGDP_R",
        "NGDP_RPCH",
        "NGDP_RPCHMK",
        "NGDP_D",
        "NGDP_FY",
        "NGDPRPC",
        "NGDPPC",
        "NGDPDPC",
        "NGDPRPPPPC",
        "PPPPC",
        "PPPSH",
        "PPPEX",
    ],
    "output_gap": ["NGAP_NPGDP"],
    "investment_savings": ["NID_NGDP", "NGSD_NGDP"],
    "prices": ["PCPI", "PCPIPCH", "PCPIE", "PCPIEPCH"],
    "labour": ["LUR", "LE", "LP"],
    "fiscal": [
        "GGR",
        "GGR_NGDP",
        "GGX",
        "GGX_NGDP",
        "GGXCNL",
        "GGXCNL_NGDP",
        "GGXONLB",
        "GGXONLB_NGDP",
        "GGSB",
        "GGSB_NPGDP",
        "GGXWDN",
        "GGXWDN_NGDP",
        "GGXWDG",
        "GGXWDG_NGDP",
    ],
    "external": ["BCA", "BCA_NGDPD"],
    "trade": [
        "TX_RPCH",
        "TXG_RPCH",
        "TM_RPCH",
        "TMG_RPCH",
        "BX",
        "BM",
        "TRADEPCH",
        "TTPCH",
        "TTTPCH",
        "TXGM_D",
        "TXGM_DPCH",
    ],
    "financial_account": [
        "BF",
        "BFD",
        "BFP",
        "BFO",
        "BFF",
        "BFRA",
    ],
    "external_debt": [
        "D",
        "D_BX",
        "D_NGDPD",
        "DS",
        "DS_BX",
        "DS_NGDPD",
        "DSI",
        "DSI_BX",
        "DSI_NGDPD",
        "DSP",
        "DSP_BX",
        "DSP_NGDPD",
    ],
    "commodity_prices": [
        # composite indices
        "PALLFNFW",
        "PNRGW",
        "PNFUELW",
        "PFOODW",
        "PFANDBW",
        "PCEREW",
        "PBEVEW",
        "PMETAW",
        "PRAWMW",
        "PTIMBW",
        "PHARDW",
        "PSOFTW",
        "PMEATW",
        "PCOFFW",
        "PSUGAW",
        "PVOILW",
        "PINDUW",
        "PSEAFW",
        "PCOALW",
        "PNGASW",
        "POILAPSPW",
        "PWOOLW",
        # energy
        "POILAPSP",
        "POILBRE",
        "POILDUB",
        "POILWTI",
        "PNGASEU",
        "PNGASJP",
        "PNGASUS",
        "PCOALAU",
        "PCOALSA",
        # metals
        "PCOPP",
        "PALUM",
        "PNICK",
        "PZINC",
        "PLEAD",
        "PTIN",
        "PIORECR",
        "PURAN",
        # food and agricultural
        "PMAIZMT",
        "PWHEAMT",
        "PRICENPQ",
        "PSOIL",
        "PSOYB",
        "PSMEA",
        "PPOIL",
        "POLVOIL",
        "PROIL",
        "PSUNO",
        "PBARL",
        "PGNUTS",
        "PCOCO",
        "PTEA",
        "PCOFFOTM",
        "PCOFFROB",
        "PSUGAISA",
        "PSUGAUSA",
        "PBANSOP",
        "PORANG",
        "PBEEF",
        "PLAMB",
        "PPORK",
        "PPOULT",
        "PHIDE",
        "PRUBB",
        "PCOTTIND",
        "PWOOLC",
        "PWOOLF",
        "PLOGORE",
        "PLOGSK",
        "PSAWMAL",
        "PSAWORE",
        "PFISH",
        "PSALM",
        "PSHRI",
    ],
}

#: Flat indicator → category lookup derived from ``IMF_INDICATOR_CATEGORIES``.
#: Use for axis labels, legend grouping, colour coding, or DataFrame joins.
#: Codes absent from ``IMF_INDICATOR_CATEGORIES`` map to ``"other"``.
IMF_INDICATOR_CATEGORY: Dict[str, str] = {
    code: cat for cat, codes in IMF_INDICATOR_CATEGORIES.items() for code in codes
}

# ============================================================================
# GLOBAL vs COUNTRY-SPECIFIC INDICATORS
# ============================================================================
# In the IMF SDMX 3.0 API, most indicators are reported per country
# (ISO-3 country codes).  Commodity price benchmarks and two aggregate macro
# series are **global** — they are published under the special "G001" (World)
# country code, not under individual country rows.
#
# When fetching global indicators you must use "G001" as the country key;
# querying them with e.g. "GBR" or "DEU" returns no data.
# ``ImfAnnualFetcher`` handles this routing automatically.

#: IMF indicator codes that are published under the IMF World aggregate
#: (SDMX country code "G001") and are **not** available per country.
#: Comprises all commodity price benchmarks plus two global macro aggregates.
IMF_GLOBAL_INDICATOR_CODES: List[str] = [
    # Global macro aggregates
    "NGDP_RPCHMK",  # World GDP, constant prices, % change (market exch. rate)
    "TRADEPCH",  # World trade of goods and services, volume, % change
    # Commodity price composite indices
    "PALLFNFW",
    "PNRGW",
    "PNFUELW",
    "PFOODW",
    "PFANDBW",
    "PCEREW",
    "PBEVEW",
    "PMETAW",
    "PRAWMW",
    "PTIMBW",
    "PHARDW",
    "PSOFTW",
    "PMEATW",
    "PCOFFW",
    "PSUGAW",
    "PVOILW",
    "PINDUW",
    "PSEAFW",
    "PCOALW",
    "PNGASW",
    "POILAPSPW",
    "PWOOLW",
    # Energy
    "POILAPSP",
    "POILBRE",
    "POILDUB",
    "POILWTI",
    "PNGASEU",
    "PNGASJP",
    "PNGASUS",
    "PCOALAU",
    "PCOALSA",
    # Metals
    "PCOPP",
    "PALUM",
    "PNICK",
    "PZINC",
    "PLEAD",
    "PTIN",
    "PIORECR",
    "PURAN",
    # Food and agricultural
    "PMAIZMT",
    "PWHEAMT",
    "PRICENPQ",
    "PSOIL",
    "PSOYB",
    "PSMEA",
    "PPOIL",
    "POLVOIL",
    "PROIL",
    "PSUNO",
    "PBARL",
    "PGNUTS",
    "PCOCO",
    "PTEA",
    "PCOFFOTM",
    "PCOFFROB",
    "PSUGAISA",
    "PSUGAUSA",
    "PBANSOP",
    "PORANG",
    "PBEEF",
    "PLAMB",
    "PPORK",
    "PPOULT",
    "PHIDE",
    "PRUBB",
    "PCOTTIND",
    "PWOOLC",
    "PWOOLF",
    "PLOGORE",
    "PLOGSK",
    "PSAWMAL",
    "PSAWORE",
    "PFISH",
    "PSALM",
    "PSHRI",
]

_GLOBAL_SET: set = set(IMF_GLOBAL_INDICATOR_CODES)

#: IMF indicator codes that are available per country (complement of
#: ``IMF_GLOBAL_INDICATOR_CODES`` within ``IMF_ALL_INDICATORS``).
#: Derived automatically — no manual maintenance needed.
IMF_COUNTRY_INDICATOR_CODES: List[str] = [
    code for code in IMF_ALL_INDICATORS if code not in _GLOBAL_SET
]

# ============================================================================
# DEFAULT INDICATOR SET  (non-redundant macro variable set for AnnualDataset)
# ============================================================================
# Used as the default value for ``AnnualDataset(indicators="default")``.
# Keys are SDMX CONCEPT codes; values are short human-readable labels.
# Organised by economic domain — each domain contributes one or two variables
# that are structurally distinct (no collinear duplicates).

IMF_DEFAULT_INDICATORS: Dict[str, str] = {
    # --- Real activity: level series (I(1), for cointegration / VECM) ---
    "NGDP_R": "Real GDP, constant prices (level, national currency)",
    # --- Real activity: growth rate (stationary, for panel / regression) ---
    "NGDP_RPCH": "Real GDP growth (%)",
    # --- Business cycle position ---
    "NGAP_NPGDP": "Output gap (% of potential GDP)",
    # --- Price level (I(1), for cointegration / VECM) ---
    "PCPI": "CPI, period average (level, index 2017=100)",
    # --- Inflation rate (stationary) ---
    "PCPIPCH": "CPI inflation, period average (%)",
    # --- Labour market ---
    "LUR": "Unemployment rate (% of labour force)",
    "LE": "Employment (persons)",
    "LP": "Population (persons)",
    # --- Investment and savings ---
    "NID_NGDP": "Total gross capital formation (% of GDP)",
    "NGSD_NGDP": "Gross national savings (% of GDP)",
    # --- Fiscal: revenue and expenditure (government size) ---
    "GGR_NGDP": "General government revenue (% of GDP)",
    "GGX_NGDP": "General government expenditure (% of GDP)",
    # --- Fiscal: flow measures ---
    "GGXCNL_NGDP": "Net lending/borrowing, general government (% of GDP)",
    "GGXONLB_NGDP": "Primary balance, general government (% of GDP)",
    "GGSB_NPGDP": "Structural balance, general government (% of potential GDP)",
    # --- Fiscal: stock measures ---
    "GGXWDG_NGDP": "Gross debt, general government (% of GDP)",
    "GGXWDN_NGDP": "Net debt, general government (% of GDP)",
    # --- External sector: current account ---
    "BCA_NGDPD": "Current account balance (% of GDP)",
    # --- Trade: volume dynamics ---
    "TX_RPCH": "Export volume growth, goods and services (%)",
    "TM_RPCH": "Import volume growth, goods and services (%)",
    "TXG_RPCH": "Export volume growth, goods only (%)",
    "TMG_RPCH": "Import volume growth, goods only (%)",
    "TRADEPCH": "Trade of goods and services, volume, % change",
    # --- GDP per capita (PPP) ---
    "NGDPRPPPPC": "GDP per capita, constant prices (PPP, intl dollars)",
}

#: Level-type IMF indicators (integrated of order 1) that receive YoY-growth
#: and HP-filter decompositions in the enriched panel.  All other IMF
#: indicators are already expressed as growth rates or ratios.
IMF_LEVEL_INDICATORS: List[str] = [
    "NGDP_R",  # Real GDP level (constant prices)
    "PCPI",  # CPI level (index 2017=100)
    "GGXWDG_NGDP",  # General government gross debt (% of GDP)
    "NGDPRPPPPC",  # GDP per capita, PPP (intl dollars)
    "LE",  # Employment (persons)
    "LP",  # Population (persons)
]

IMF_SOURCE_CONFIG = EconomicSourceConfig(
    source_name="IMF",
    dataset_id=IMF_DATASET_ID,
    native_frequency=IMF_DEFAULT_FREQUENCY,
    default_concepts=tuple(IMF_DEFAULT_INDICATORS.keys()),
    level_concepts=tuple(IMF_LEVEL_INDICATORS),
    output_concepts=tuple(IMF_DEFAULT_INDICATORS.keys()),
    supported_frequencies=("A",),
    frequency_concepts={"A": tuple(IMF_DEFAULT_INDICATORS.keys())},
)
