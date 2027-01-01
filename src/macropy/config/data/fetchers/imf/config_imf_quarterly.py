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
IMF_QUARTERLY_SDMX21_BASE_URL = "https://api.imf.org/external/sdmx/2.1"
IMF_QUARTERLY_AGENCY = "IMF.STA"
IMF_QUARTERLY_FREQUENCY = "Q"
IMF_QUARTERLY_REQUEST_DELAY = 5.0
IMF_QUARTERLY_RETRIES = 3
IMF_QUARTERLY_AREA_BATCH_SIZE = 50

# ``key`` follows the dimension order of the named dataflow. ``{area}`` is
# replaced with the requested IMF area code. Output names are canonical
# MacroPy concepts, not assertions of exact WEO methodological equivalence.
# Provider variants are selected per concept: SA real GDP and NSA real GDP,
# for example, remain distinct series with distinct output names.
IMF_QUARTERLY_SERIES: Dict[str, Dict[str, Any]] = {
    "NGDP": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.V.SA.XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "current_prices",
        "seasonal_adjustment": "SA",
        "processing": "officially seasonally adjusted",
    },
    "NGDP_NSA": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.V.NSA.XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "current_prices",
        "seasonal_adjustment": "NSA",
        "processing": "reported, not seasonally adjusted",
    },
    "NGDP_R": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.Q.SA.XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "constant_prices",
        "seasonal_adjustment": "SA",
        "processing": "official constant-price, seasonally adjusted real GDP",
    },
    "NGDP_R_NSA": {
        "flow": "QNEA",
        "key": "{area}.B1GQ.Q.NSA.XDC.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "price_basis": "constant_prices",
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
    "LABOR_FORCE_PERSONS": {
        "flow": "LS",
        "key": "{area}.LF.PE.Q",
        "kind": "level",
        "unit": "persons",
        "processing": "reported labor force, persons",
    },
    "UNEMPLOYED_PERSONS": {
        "flow": "LS",
        "key": "{area}.UP.PE.Q",
        "kind": "level",
        "unit": "persons",
        "processing": "reported unemployed persons",
    },
    "IMF_WAGE_RATE_INDEX": {
        "flow": "LS",
        "key": "{area}.WR.IX.Q",
        "kind": "index",
        "unit": "index",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "index level",
        "processing": (
            "IMF LS wage-rate index, native quarterly frequency. The provider "
            "has no seasonal-adjustment dimension for this series; retain the "
            "index level and derive growth locally when needed."
        ),
    },
    "PCPI": {
        "flow": "CPI",
        "key": "{area}.CPI._T.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "reported all-items consumer price index",
    },
    "PPI_INDEX": {
        "flow": "PPI",
        "key": "{area}.PPI.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "reported all-items producer price index, provider reference base",
    },
    "PPI_YOY": {"flow": "PPI", "key": "{area}.PPI.YOY_PCH_PT.Q", "kind": "rate"},
    "WPI_INDEX": {
        "flow": "PPI",
        "key": "{area}.WPI.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "raw wholesale price index; distinct from producer prices",
    },
    "PRODUCTION_INDEX": {
        "flow": "PI",
        "key": "{area}.IND.SA_IX.Q",
        "kind": "index",
        "unit": "index",
        "seasonal_adjustment": "SA",
        "provider_transformation": "index",
    },
    "PRODUCTION_MANUFACTURING_INDEX": {
        "flow": "PI",
        "key": "{area}.C.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "raw quarterly manufacturing production index; no SA dimension",
    },
    "PRODUCTION_CONSTRUCTION_INDEX": {
        "flow": "PI",
        "key": "{area}.F.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "raw quarterly construction production index; no SA dimension",
    },
    "PRODUCTION_ELECTRICITY_INDEX": {
        "flow": "PI",
        "key": "{area}.D.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "raw quarterly electricity production index; no SA dimension",
    },
    "PRODUCTION_MINING_INDEX": {
        "flow": "PI",
        "key": "{area}.B.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "raw quarterly mining and quarrying production index; no SA dimension",
    },
    "PRODUCTION_MINING_CRUDE_OIL_INDEX": {
        "flow": "PI",
        "key": "{area}.B06.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": "raw quarterly mining crude-oil production index; no SA dimension",
    },
    "CB_POLICY_RATE": {
        "flow": "MFS_IR",
        "key": "{area}.MFS166_RT_PT_A_PT.Q",
        "kind": "rate",
        "unit": "percent_per_annum",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "annualised_rate",
        "processing": (
            "IMF-reported central-bank policy-related interest rate; quarterly "
            "frequency, country coverage varies"
        ),
    },
    "BROAD_MONEY": {
        "flow": "MFS_MA",
        "key": "{area}.BM_MAI.{unit}.Q",
        # The UNIT codelist/data query confirms that the provider reports this
        # measure in XDC for non-US focus countries and USD for the US. Keep
        # units configured even where no observations exist so the coverage
        # checker can distinguish provider no-data from an unqueryable key.
        "unit_by_area": {
            **dict.fromkeys(
                (
                    "ARG",
                    "AUS",
                    "AUT",
                    "BEL",
                    "BGR",
                    "BRA",
                    "CAN",
                    "CHE",
                    "CHL",
                    "CHN",
                    "COL",
                    "CYP",
                    "CZE",
                    "DEU",
                    "DNK",
                    "ESP",
                    "EST",
                    "FIN",
                    "FRA",
                    "GBR",
                    "GRC",
                    "HKG",
                    "HRV",
                    "HUN",
                    "IDN",
                    "IND",
                    "IRL",
                    "ISL",
                    "ITA",
                    "JPN",
                    "KOR",
                    "LTU",
                    "LUX",
                    "LVA",
                    "MLT",
                    "MEX",
                    "MYS",
                    "NLD",
                    "NOR",
                    "NZL",
                    "PER",
                    "PHL",
                    "POL",
                    "PRT",
                    "ROU",
                    "RUS",
                    "SAU",
                    "SGP",
                    "SVK",
                    "SVN",
                    "SWE",
                    "THA",
                    "TUR",
                    "VNM",
                    "ZAF",
                ),
                "XDC",
            ),
            "USA": "USD",
        },
        "kind": "stock",
        "unit": "country_specific_currency",
        "seasonal_adjustment": "provider-defined; raw BM_MAI level",
        "provider_transformation": "level",
        "processing": (
            "IMF national-definition broad money level; USD for USA and "
            "domestic currency (XDC) for the other configured focus areas"
        ),
    },
    "IMF_ODC_PRIVATE_CLAIMS_XDC": {
        "flow": "MFS_ODC",
        "key": "{area}.ODCORP_A_ACO_PS_ODCS.XDC.Q",
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "Other depository corporations' assets, claims on private sector, "
            "reported in domestic currency; not equivalent to total-economy credit"
        ),
    },
    "IMF_CENTRAL_BANK_TOTAL_ASSETS_XDC": {
        "flow": "MFS_CBS",
        "key": "{area}.S121_A_TA_ASEC_CB1SR.XDC.Q",
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "Central-bank balance sheet total assets, all sectors, reported "
            "in domestic currency"
        ),
    },
    # FSIC reports aggregate sector balance-sheet components. The raw stock
    # components below are only requested for areas where live quarterly
    # observations were verified; the FSI ratios remain separately selectable.
    "IMF_HOUSEHOLD_DEBT_STOCK_XDC": {
        "flow": "FSIC",
        "flow_version": "13.0.1",
        "api_version": "2.1",
        "key": "{area}.S14.FSI179_S14DEBT_XDC.Q",
        "unit_by_area": {
            "AUS": "XDC",
            "BRA": "XDC",
            "CAN": "XDC",
            "DNK": "XDC",
            "GBR": "XDC",
            "IDN": "XDC",
            "KOR": "XDC",
            "LTU": "XDC",
            "MEX": "XDC",
            "NOR": "XDC",
            "POL": "XDC",
            "ROU": "XDC",
            "SWE": "XDC",
            "THA": "XDC",
        },
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "IMF FSIC household debt component, sector S14, reported in domestic "
            "currency. This is the raw numerator component of the household "
            "debt-to-GDP FSI; provider SCALE metadata must be retained."
        ),
    },
    "IMF_NFC_DEBT_STOCK_XDC": {
        "flow": "FSIC",
        "flow_version": "13.0.1",
        "api_version": "2.1",
        "key": "{area}.S11.FSI637_TDEBT_XDC.Q",
        "unit_by_area": {
            "AUS": "XDC",
            "CAN": "XDC",
            "GBR": "XDC",
            "IDN": "XDC",
            "KOR": "XDC",
            "LTU": "XDC",
            "NOR": "XDC",
            "POL": "XDC",
            "ROU": "XDC",
            "SWE": "XDC",
        },
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "IMF FSIC total-debt component for non-financial corporations, "
            "sector S11, reported in domestic currency. This is the raw "
            "numerator component of the debt-to-equity FSI."
        ),
    },
    "IMF_NFC_EQUITY_STOCK_XDC": {
        "flow": "FSIC",
        "flow_version": "13.0.1",
        "api_version": "2.1",
        "key": "{area}.S11.FSI637_F51_XDC.Q",
        "unit_by_area": {
            "AUS": "XDC",
            "CAN": "XDC",
            "GBR": "XDC",
            "IDN": "XDC",
            "KOR": "XDC",
            "LTU": "XDC",
            "NOR": "XDC",
            "POL": "XDC",
            "ROU": "XDC",
            "SWE": "XDC",
        },
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "IMF FSIC equity component for non-financial corporations, sector "
            "S11, reported in domestic currency. This is the raw denominator "
            "component of the debt-to-equity FSI."
        ),
    },
    "IMF_HOUSEHOLD_DEBT_TO_GDP_PCT": {
        "flow": "FSIC",
        "flow_version": "13.0.1",
        "api_version": "2.1",
        "key": "{area}.S14.FSI179_AFSI_PT.Q",
        "unit_by_area": {
            "AUT": "PT",
            "BEL": "PT",
            "USA": "PT",
            "DEU": "PT",
            "ESP": "PT",
            "FRA": "PT",
            "GBR": "PT",
            "GRC": "PT",
            "HRV": "PT",
            "IRL": "PT",
            "ITA": "PT",
            "KOR": "PT",
            "LTU": "PT",
            "LUX": "PT",
            "MLT": "PT",
            "MEX": "PT",
            "NOR": "PT",
            "POL": "PT",
            "PRT": "PT",
            "ROU": "PT",
            "SWE": "PT",
            "THA": "PT",
            "IDN": "PT",
            "BRA": "PT",
            "CAN": "PT",
            "DNK": "PT",
            "AUS": "PT",
        },
        "kind": "rate",
        "unit": "percent",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "provider-reported ratio",
        "processing": (
            "IMF FSIC additional FSI: household debt as a percentage of GDP. "
            "The IMF FSI guide specifies annualized GDP as denominator. Keep "
            "as an optional provider ratio; use the debt stock component where "
            "available when deriving ratios locally."
        ),
    },
    "IMF_HOUSEHOLD_DEBT_SERVICE_TO_INCOME_PCT": {
        "flow": "FSIC",
        "flow_version": "13.0.1",
        "api_version": "2.1",
        "key": "{area}.S14.FSI85_AFSI_PT.Q",
        "unit_by_area": {
            "AUS": "PT",
            "BRA": "PT",
            "DEU": "PT",
            "FRA": "PT",
            "ITA": "PT",
            "NOR": "PT",
            "PRT": "PT",
            "ROU": "PT",
            "SWE": "PT",
            "USA": "PT",
        },
        "kind": "rate",
        "unit": "percent",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "provider-reported ratio",
        "processing": (
            "IMF FSIC household debt service and principal payments as a "
            "percentage of income (gross disposable income); provider-compiled "
            "quarterly ratio, retained separately from debt-to-GDP and raw "
            "debt stocks."
        ),
    },
    "IMF_NFC_DEBT_TO_EQUITY_PCT": {
        "flow": "FSIC",
        "flow_version": "13.0.1",
        "api_version": "2.1",
        "key": "{area}.S11.FSI637_AFSI_PT.Q",
        "unit_by_area": {
            "AUS": "PT",
            "AUT": "PT",
            "BEL": "PT",
            "CAN": "PT",
            "ESP": "PT",
            "FRA": "PT",
            "GBR": "PT",
            "GRC": "PT",
            "HRV": "PT",
            "IDN": "PT",
            "IRL": "PT",
            "ITA": "PT",
            "KOR": "PT",
            "LTU": "PT",
            "LVA": "PT",
            "MLT": "PT",
            "NOR": "PT",
            "POL": "PT",
            "PRT": "PT",
            "ROU": "PT",
            "SWE": "PT",
            "USA": "PT",
        },
        "kind": "rate",
        "unit": "percent",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "provider-reported ratio",
        "processing": (
            "IMF FSIC additional FSI: non-financial-corporate total debt to "
            "equity. Keep as an optional provider ratio, with raw debt and "
            "equity components preferred where both are available."
        ),
    },
    # FSIBSIS total liabilities add balance-sheet scope beyond the separately
    # mapped FSIC debt components. Restrict areas to those where the provider
    # reports observations that differ from the existing debt series.
    "IMF_HOUSEHOLD_TOTAL_LIABILITIES_XDC": {
        "flow": "FSIBSIS",
        "flow_version": "18.0.0",
        "api_version": "2.1",
        "key": "{area}.S14.TL_L_XDC.Q",
        "unit_by_area": {
            "AUS": "XDC",
            "CAN": "XDC",
            "KOR": "XDC",
            "LTU": "XDC",
            "POL": "XDC",
            "ROU": "XDC",
            "SWE": "XDC",
        },
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "IMF FSIBSIS total liabilities for households (S14), native "
            "quarterly stock in domestic currency. This adds liabilities "
            "beyond the FSIC household-debt component in at least some "
            "reported periods; retain provider SCALE and raw OBS_VALUE."
        ),
    },
    "IMF_NFC_TOTAL_LIABILITIES_XDC": {
        "flow": "FSIBSIS",
        "flow_version": "18.0.0",
        "api_version": "2.1",
        "key": "{area}.S11.TL_L_XDC.Q",
        "unit_by_area": {
            "AUS": "XDC",
            "IDN": "XDC",
            "LTU": "XDC",
            "ROU": "XDC",
            "SWE": "XDC",
        },
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            "IMF FSIBSIS total liabilities for non-financial corporations "
            "(S11), native quarterly stock in domestic currency. This adds "
            "liabilities beyond the FSIC corporate-debt component in at least "
            "some reported periods; retain provider SCALE and raw OBS_VALUE."
        ),
    },
    "MG": {"flow": "ITG", "key": "{area}.MG.CIF_XDC.Q", "kind": "flow"},
    "XG": {"flow": "ITG", "key": "{area}.XG.FOB_XDC.Q", "kind": "flow"},
    "IMPORT_GOODS_VOLUME_INDEX": {
        "flow": "ITG",
        "key": "{area}.MG_VI.CIF_IX.Q",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "CIF_IX",
        "processing": (
            "IMF ITG import-of-goods volume index, quarterly native level; "
            "CIF index transformation; no seasonal-adjustment dimension."
        ),
    },
    "EXPORT_GOODS_VOLUME_INDEX": {
        "flow": "ITG",
        "key": "{area}.XG_VI.FOB_IX.Q",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "FOB_IX",
        "processing": (
            "IMF ITG export-of-goods volume index, quarterly native level; "
            "FOB index transformation; no seasonal-adjustment dimension."
        ),
    },
    "IMPORT_GOODS_PRICE_INDEX": {
        "flow": "ITG",
        "key": "{area}.MPI.CIF_IX.Q",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "CIF_IX",
        "processing": (
            "IMF ITG import price index, quarterly native level; CIF index "
            "transformation; no seasonal-adjustment dimension."
        ),
    },
    "EXPORT_GOODS_PRICE_INDEX": {
        "flow": "ITG",
        "key": "{area}.EPI.FOB_IX.Q",
        "kind": "index",
        "unit": "index; provider reference base",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "FOB_IX",
        "processing": (
            "IMF ITG export price index, quarterly native level; FOB index "
            "transformation; no seasonal-adjustment dimension."
        ),
    },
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
    "BOP_CAPITAL_ACCOUNT_BALANCE_USD": {
        "flow": "BOP",
        "key": "{area}.NETCD_T.KAB.USD.Q",
        "kind": "flow",
        "unit": "USD",
        "processing": (
            "capital account balance, credits less debits; raw quarterly USD "
            "flow without seasonal adjustment"
        ),
    },
    "BOP_FINANCIAL_ACCOUNT_BALANCE_USD": {
        "flow": "BOP",
        "key": "{area}.NNAFANIL_T.FAB.USD.Q",
        "kind": "flow",
        "unit": "USD",
        "processing": (
            "financial account balance, net acquisition of financial assets "
            "less net incurrence of liabilities; raw quarterly USD flow "
            "without seasonal adjustment"
        ),
    },
    "REER_IX": {
        "flow": "EER",
        "key": "{area}.REER_IX_RY2010_ACW_RCPI.Q",
        "kind": "index",
        "unit": "index_2010_100",
        "processing": "CPI-adjusted real effective exchange rate",
    },
    "REER_ULC_IX": {
        "flow": "EER",
        "key": "{area}.REER_IX_RY2010_AEW_RULC.Q",
        "kind": "index",
        "unit": "index_2010_100",
        "provider_transformation": "index",
        "processing": (
            "Real effective exchange rate index adjusted by relative unit "
            "labor costs, 2010=100; provider scope is advanced economies."
        ),
    },
    "NEER_IX": {
        "flow": "EER",
        "key": "{area}.NEER_IX_RY2010_ACW.Q",
        "kind": "index",
        "unit": "index_2010_100",
        "provider_transformation": "index",
        "processing": (
            "Nominal effective exchange rate index, 2010=100, "
            "all-country weighted index"
        ),
    },
    "FX_XDC_USD": {
        "flow": "ER",
        "key": "{area}.XDC_USD.PA_RT.Q",
        "kind": "rate",
        "unit": "domestic_currency_per_usd",
        "processing": "period average",
    },
}

# FSIBSIS raw sector balance-sheet components. Restrict each concept to
# country-sector pairs with provider observations beyond one-off coverage.
IMF_FSIBSIS_SECTOR_STOCKS: Dict[str, Dict[str, Any]] = {
    "IMF_HOUSEHOLD_FINANCIAL_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "FA_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "KOR", "LTU", "NOR", "POL", "ROU", "SWE"],
        "label": "household financial assets",
    },
    "IMF_HOUSEHOLD_NONFINANCIAL_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "NFA_A_XDC",
        "areas": ["AUS", "CAN", "NOR", "POL", "SWE"],
        "label": "household nonfinancial assets",
    },
    "IMF_HOUSEHOLD_TOTAL_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "TA_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "KOR", "LTU", "NOR", "POL", "ROU", "SWE"],
        "label": "household total assets",
    },
    "IMF_NFC_FINANCIAL_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "FA_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "LTU", "POL", "ROU", "SWE"],
        "label": "non-financial-corporate financial assets",
    },
    "IMF_NFC_NONFINANCIAL_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "NFA_A_XDC",
        "areas": ["AUS", "CAN", "LTU", "POL", "ROU", "SWE"],
        "label": "non-financial-corporate nonfinancial assets",
    },
    "IMF_NFC_TOTAL_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "TA_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "LTU", "POL", "ROU", "SWE"],
        "label": "non-financial-corporate total assets",
    },
    "IMF_HOUSEHOLD_CURRENCY_DEPOSITS_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "F2_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "KOR", "LTU", "NOR", "POL", "ROU", "SWE"],
        "label": "household currency and deposit assets",
    },
    "IMF_HOUSEHOLD_DEBT_SECURITIES_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "F3_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "KOR", "LTU", "NOR", "POL", "ROU", "SWE"],
        "label": "household debt-security assets",
    },
    "IMF_HOUSEHOLD_LOANS_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "F4_A_XDC",
        "areas": ["KOR", "LTU", "NOR", "POL", "ROU"],
        "label": "household loans assets",
    },
    "IMF_HOUSEHOLD_EQUITY_FUND_SHARES_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "F5_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "KOR", "LTU", "NOR", "POL", "ROU", "SWE"],
        "label": "household equity and investment-fund-share assets",
    },
    "IMF_HOUSEHOLD_OTHER_FINANCIAL_ASSETS_XDC": {
        "sector": "S14",
        "indicator": "OFA_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "KOR", "LTU", "NOR", "POL", "ROU", "SWE"],
        "label": "household other financial assets",
    },
    "IMF_NFC_CURRENCY_DEPOSITS_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "F2_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "LTU", "POL", "SWE"],
        "label": "non-financial-corporate currency and deposit assets",
    },
    "IMF_NFC_DEBT_SECURITIES_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "F3_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "SWE"],
        "label": "non-financial-corporate debt-security assets",
    },
    "IMF_NFC_EQUITY_FUND_SHARES_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "F5_A_XDC",
        "areas": ["AUS", "CAN", "GBR", "LTU", "SWE"],
        "label": "non-financial-corporate equity and investment-fund-share assets",
    },
    "IMF_NFC_OTHER_FINANCIAL_ASSETS_XDC": {
        "sector": "S11",
        "indicator": "OFA_A_XDC",
        "areas": ["AUS", "CAN", "LTU", "POL", "SWE"],
        "label": "non-financial-corporate other financial assets",
    },
    "IMF_NFC_DEBT_SECURITIES_LIABILITIES_XDC": {
        "sector": "S11",
        "indicator": "F3_L_XDC",
        "areas": ["AUS", "CAN", "GBR", "POL", "SWE"],
        "label": "non-financial-corporate debt securities liabilities",
    },
    "IMF_NFC_LOAN_LIABILITIES_XDC": {
        "sector": "S11",
        "indicator": "F4_L_XDC",
        "areas": ["AUS", "CAN", "GBR", "LTU", "POL", "SWE"],
        "label": "non-financial-corporate loan liabilities",
    },
    "IMF_HOUSEHOLD_LOAN_LIABILITIES_XDC": {
        "sector": "S14",
        "indicator": "F4_L_XDC",
        "areas": ["AUS", "CAN", "GBR", "NOR", "SWE"],
        "label": "household loan liabilities",
    },
}
for _concept, _stock in IMF_FSIBSIS_SECTOR_STOCKS.items():
    IMF_QUARTERLY_SERIES[_concept] = {
        "flow": "FSIBSIS",
        "flow_version": "18.0.0",
        "api_version": "2.1",
        "key": f"{{area}}.{_stock['sector']}.{_stock['indicator']}.Q",
        "unit_by_area": dict.fromkeys(_stock["areas"], "XDC"),
        "kind": "stock",
        "unit": "domestic_currency",
        "seasonal_adjustment": "not_applicable",
        "provider_transformation": "level",
        "processing": (
            f"IMF FSIBSIS {_stock['label']}, raw quarterly stock in domestic "
            "currency. Preserve the provider OBS_VALUE and SCALE metadata."
        ),
    }

# CPI item indexes use the IMF CPI dataflow's COICOP 1999 dimension. Keep
# headline CPI separate and preserve each raw quarterly component index.
IMF_CPI_COMPONENTS: Dict[str, str] = {
    "CP01": "Food and non-alcoholic beverages",
    "CP02": "Alcoholic beverages, tobacco and narcotics",
    "CP03": "Clothing and footwear",
    "CP04": "Housing, water, electricity, gas and other fuels",
    "CP05": "Furnishings, household equipment and routine maintenance",
    "CP06": "Health",
    "CP07": "Transport",
    "CP08": "Communication",
    "CP09": "Recreation and culture",
    "CP10": "Education",
    "CP11": "Restaurants and hotels",
    "CP12": "Miscellaneous goods and services",
}
for _item_code, _item_name in IMF_CPI_COMPONENTS.items():
    IMF_QUARTERLY_SERIES[f"PCPI_{_item_code}"] = {
        "flow": "CPI",
        "key": f"{{area}}.CPI.{_item_code}.IX.Q",
        "kind": "index",
        "unit": "index",
        "provider_transformation": "index",
        "processing": (
            f"raw quarterly IMF consumer price index for {_item_name}; "
            "the dataflow has no seasonal-adjustment dimension"
        ),
    }

# Quarterly government-finance accounts. Select accrual-basis transaction
# measures (no TCB suffix) and keep components distinct from the existing
# aggregate revenue, expenditure, and net-lending series.
IMF_QGFS_COMPONENTS: Dict[str, Dict[str, str]] = {
    "QGFS_TAX_REVENUE_XDC": {
        "indicator": "G11_T_XDC",
        "label": "tax revenue",
    },
    "QGFS_TAX_INCOME_PROFITS_XDC": {
        "indicator": "G111_T_XDC",
        "label": "taxes on income, profits, and capital gains",
    },
    "QGFS_TAX_GOODS_SERVICES_XDC": {
        "indicator": "G114_T_XDC",
        "label": "taxes on goods and services",
    },
    "QGFS_TAX_PAYROLL_XDC": {
        "indicator": "G112_T_XDC",
        "label": "taxes on payroll and workforce",
    },
    "QGFS_TAX_PROPERTY_XDC": {
        "indicator": "G113_T_XDC",
        "label": "taxes on property",
    },
    "QGFS_TAX_INTERNATIONAL_TRADE_XDC": {
        "indicator": "G115_T_XDC",
        "label": "taxes on international trade and transactions",
    },
    "QGFS_GRANTS_RECEIVABLE_XDC": {
        "indicator": "G13_T_XDC",
        "label": "grants receivable",
    },
    "QGFS_SOCIAL_CONTRIBUTIONS_XDC": {
        "indicator": "G12_T_XDC",
        "label": "social contributions",
    },
    "QGFS_OTHER_REVENUE_XDC": {
        "indicator": "G14_T_XDC",
        "label": "other revenue",
    },
    "QGFS_EXPENSE_XDC": {
        "indicator": "G2_T_XDC",
        "label": "expense",
    },
    "QGFS_COMPENSATION_EMPLOYEES_XDC": {
        "indicator": "G21_T_XDC",
        "label": "compensation of employees",
    },
    "QGFS_USE_GOODS_SERVICES_XDC": {
        "indicator": "G22_T_XDC",
        "label": "use of goods and services",
    },
    "QGFS_INTEREST_PAYABLE_XDC": {
        "indicator": "G24_T_XDC",
        "label": "interest payable",
    },
    "QGFS_SOCIAL_BENEFITS_XDC": {
        "indicator": "G27_T_XDC",
        "label": "social benefits",
    },
    "QGFS_OTHER_EXPENSE_XDC": {
        "indicator": "G28_T_XDC",
        "label": "other expense",
    },
    "QGFS_CONSUMPTION_FIXED_CAPITAL_XDC": {
        "indicator": "G23_T_XDC",
        "label": "consumption of fixed capital",
    },
    "QGFS_SUBSIDIES_PAYABLE_XDC": {
        "indicator": "G25_T_XDC",
        "label": "subsidies payable",
    },
    "QGFS_GRANTS_PAYABLE_XDC": {
        "indicator": "G26_T_XDC",
        "label": "grants payable",
    },
    "QGFS_INVESTMENT_NONFINANCIAL_ASSETS_XDC": {
        "indicator": "G31_A_T_XDC",
        "label": "investment in nonfinancial assets",
    },
    "QGFS_NET_ACQUISITION_FINANCIAL_ASSETS_XDC": {
        "indicator": "G32_FA_T_XDC",
        "label": "net acquisition of financial assets",
    },
    "QGFS_NET_INCURRENCE_LIABILITIES_XDC": {
        "indicator": "G33_L_T_XDC",
        "label": "net incurrence of liabilities",
    },
    "QGFS_GROSS_OPERATING_BALANCE_XDC": {
        "indicator": "GGOB_T_XDC",
        "label": "gross operating balance",
    },
    "QGFS_NET_OPERATING_BALANCE_XDC": {
        "indicator": "GNOB_T_XDC",
        "label": "net operating balance",
    },
    "QGFS_OVERALL_PRIMARY_BALANCE_XDC": {
        "indicator": "OVPBAL_T_XDC",
        "label": "overall primary balance",
    },
}
for _concept, _qgfs in IMF_QGFS_COMPONENTS.items():
    IMF_QUARTERLY_SERIES[_concept] = {
        "flow": "QGFS",
        "key": f"{{area}}.SOO.S13.{_qgfs['indicator']}.Q",
        "kind": "flow",
        "unit": "domestic_currency",
        "processing": (
            f"{_qgfs['label']}, general government, accrual-basis "
            "transactions, domestic currency; no seasonal-adjustment dimension"
        ),
    }

IMF_QGFS_STOCKS: Dict[str, Dict[str, str]] = {
    "QGFS_DEBT_SECURITIES_LIABILITIES_XDC": {
        "indicator": "F3_L_SP_XDC",
        "label": "debt securities, liabilities, stock positions",
    },
    "QGFS_LOANS_LIABILITIES_XDC": {
        "indicator": "F4_L_SP_XDC",
        "label": "loans, liabilities, stock positions",
    },
    "QGFS_FINANCIAL_ASSETS_XDC": {
        "indicator": "FA_FA_SP_XDC",
        "label": "financial assets, stock positions",
    },
    "QGFS_LIABILITIES_XDC": {
        "indicator": "L_L_SP_XDC",
        "label": "liabilities, stock positions",
    },
    "QGFS_NONFINANCIAL_ASSETS_XDC": {
        "indicator": "NFA_A_SP_XDC",
        "label": "nonfinancial assets, stock positions",
    },
}
for _concept, _qgfs in IMF_QGFS_STOCKS.items():
    IMF_QUARTERLY_SERIES[_concept] = {
        "flow": "QGFS",
        "key": f"{{area}}.BS.S13.{_qgfs['indicator']}.Q",
        "kind": "stock",
        "unit": "domestic_currency",
        "processing": (
            f"{_qgfs['label']}, general government, domestic currency; "
            "provider balance-sheet position, not a flow"
        ),
    }

IMF_BOP_COMPONENTS: Dict[str, Dict[str, str]] = {
    "BOP_GOODS_NET_USD": {
        "indicator": "G",
        "label": "goods balance, credits less debits",
    },
    "BOP_SERVICES_NET_USD": {
        "indicator": "S",
        "label": "services balance, credits less debits",
    },
    "BOP_PRIMARY_INCOME_NET_USD": {
        "indicator": "IN1",
        "label": "primary income balance, credits less debits",
    },
    "BOP_SECONDARY_INCOME_NET_USD": {
        "indicator": "IN2",
        "label": "secondary income balance, credits less debits",
    },
    "BOP_COMPENSATION_EMPLOYEES_NET_USD": {
        "indicator": "D1",
        "label": "compensation of employees, credits less debits",
    },
    "BOP_TRANSPORT_SERVICES_NET_USD": {
        "indicator": "SC",
        "label": "transport services balance, credits less debits",
    },
    "BOP_TRAVEL_SERVICES_NET_USD": {
        "indicator": "SD",
        "label": "travel services balance, credits less debits",
    },
    "BOP_CONSTRUCTION_SERVICES_NET_USD": {
        "indicator": "SE",
        "label": "construction services balance, credits less debits",
    },
    "BOP_INSURANCE_PENSION_SERVICES_NET_USD": {
        "indicator": "SF",
        "label": "insurance and pension services balance, credits less debits",
    },
    "BOP_FINANCIAL_SERVICES_NET_USD": {
        "indicator": "SG",
        "label": "financial services balance, credits less debits",
    },
    "BOP_INTELLECTUAL_PROPERTY_SERVICES_NET_USD": {
        "indicator": "SH",
        "label": "charges for use of intellectual property, net balance",
    },
    "BOP_TELECOM_COMPUTER_INFO_SERVICES_NET_USD": {
        "indicator": "SI",
        "label": "telecommunications, computer, and information services balance",
    },
    "BOP_OTHER_BUSINESS_SERVICES_NET_USD": {
        "indicator": "SJ",
        "label": "other business services balance, credits less debits",
    },
    "BOP_PERSONAL_CULTURAL_RECREATIONAL_SERVICES_NET_USD": {
        "indicator": "SK",
        "label": "personal, cultural, and recreational services balance",
    },
    "BOP_GOVERNMENT_SERVICES_NET_USD": {
        "indicator": "SL",
        "label": "government goods and services balance, credits less debits",
    },
}
for _concept, _bop in IMF_BOP_COMPONENTS.items():
    IMF_QUARTERLY_SERIES[_concept] = {
        "flow": "BOP",
        "key": f"{{area}}.NETCD_T.{_bop['indicator']}.USD.Q",
        "kind": "flow",
        "unit": "USD",
        "processing": (
            f"{_bop['label']}; quarterly BOP flow in USD; "
            "no seasonal-adjustment dimension"
        ),
    }

# QNEA expenditure components. The raw IMF series key dimensions encode the
# transaction, price basis (Q=constant prices, V=current prices), adjustment,
# unit, and frequency. Keep the variants separate so callers can select SA or
# NSA and constant or current prices per concept instead of applying one global
# transformation choice.
IMF_QNEA_COMPONENTS: Dict[str, str] = {
    "P3": "final consumption expenditure",
    "P3_PS": "private final consumption expenditure",
    "P3_S14": "household final consumption expenditure",
    "P3_S13": "general government final consumption expenditure",
    "P51G": "gross fixed capital formation",
    "P52": "changes in inventories",
    "P6": "exports of goods and services",
    "P7": "imports of goods and services",
    "P61": "exports of goods",
    "P62": "exports of services",
    "P71": "imports of goods",
    "P72": "imports of services",
}

for _transaction, _label in IMF_QNEA_COMPONENTS.items():
    for _price_code, _price_suffix, _price_basis in (
        ("Q", "REAL", "constant_prices"),
        ("V", "NOMINAL", "current_prices"),
    ):
        for _adjustment, _adjustment_suffix in (("SA", "SA"), ("NSA", "NSA")):
            _concept = f"QNEA_{_transaction}_{_price_suffix}_{_adjustment_suffix}"
            IMF_QUARTERLY_SERIES[_concept] = {
                "flow": "QNEA",
                "key": (f"{{area}}.{_transaction}.{_price_code}.{_adjustment}.XDC.Q"),
                "kind": "flow",
                "unit": "domestic_currency",
                "price_basis": _price_basis,
                "seasonal_adjustment": _adjustment,
                "processing": f"{_label}, {_price_basis}, {_adjustment}",
            }

IMF_PCPS_RAW_PRICE_CODES: List[str] = [
    "PALUM",
    "PAPPLE",
    "PBANSOP",
    "PBARL",
    "PBEEF",
    "PCHANA",
    "PCHROM",
    "PCOALAU",
    "PCOALSA",
    "PCOBA",
    "PCOCO",
    "PCOFFOTM",
    "PCOFFROB",
    "PCOIL",
    "PCOPP",
    "PCOTTIND",
    "PDAP",
    "PFSHMEAL",
    "PGNUTS",
    "PGOLD",
    "PHIDE",
    "PIORECR",
    "PLAMB",
    "PLEAD",
    "PLITH",
    "PLMMODY",
    "PLOGORE",
    "PLOGSK",
    "PMAIZMT",
    "PMANGELE",
    "PMILK",
    "PNGASEU",
    "PNGASJP",
    "PNGASUS",
    "PNICK",
    "POATS",
    "POILAPSP",
    "POILBRE",
    "POILDUB",
    "POILWTI",
    "POLVOIL",
    "PORANG",
    "PPALLA",
    "PPLAT",
    "PPOIL",
    "PPORK",
    "PPOTASH",
    "PPOULT",
    "PPROPANE",
    "PREODOM",
    "PRICENPQ",
    "PROIL",
    "PRUBB",
    "PSALM",
    "PSAWMAL",
    "PSAWORE",
    "PSHRI",
    "PSILLUMP",
    "PSILVER",
    "PSMEA",
    "PSOIL",
    "PSORG",
    "PSOYB",
    "PSUGAISA",
    "PSUGAUSA",
    "PSUNO",
    "PTEA",
    "PTEAINDIA",
    "PTEAMOM",
    "PTEASL",
    "PTIN",
    "PTOMATO",
    "PURAN",
    "PUREA",
    "PVANPENT",
    "PWHEAMT",
    "PWOOLC",
    "PWOOLF",
    "PZINC",
]
IMF_PCPS_INDEX_CODES: List[str] = [
    "LMICS",
    "PAGRI",
    "PALLFNF",
    "PALLMETA",
    "PBEVE",
    "PCERE",
    "PCOAL",
    "PCOFF",
    "PENTM",
    "PEXGALL",
    "PEXGMETA",
    "PFANDB",
    "PFERT",
    "PFOOD",
    "PHARD",
    "PINDU",
    "PMEAT",
    "PMETA",
    "PNFUEL",
    "PNGAS",
    "PNRG",
    "PPMETA",
    "PRAWM",
    "PSEAF",
    "PSOFT",
    "PSUGA",
    "PTIMB",
    "PVOIL",
    "PWOOL",
]
_COMMODITIES: List[str] = [*IMF_PCPS_RAW_PRICE_CODES, *IMF_PCPS_INDEX_CODES]
for _concept in _COMMODITIES:
    _is_raw_price = _concept in IMF_PCPS_RAW_PRICE_CODES
    IMF_QUARTERLY_SERIES[_concept] = {
        "flow": "PCPS",
        "agency": "IMF.RES",
        "key": f"G001.{_concept}.{'USD' if _is_raw_price else 'INDEX'}.Q",
        "kind": "level" if _is_raw_price else "index",
        "unit": (
            "USD_per_provider_quote_unit"
            if _is_raw_price
            else (
                "index_1990_100"
                if _concept == "LMICS"
                else "provider_index"
                if _concept == "PENTM"
                else "index_2016_100"
            )
        ),
        "provider_transformation": "USD price level" if _is_raw_price else "index",
        "processing": (
            "raw USD commodity price level; quote quantity is defined by the "
            "IMF indicator code"
            if _is_raw_price
            else "provider commodity basket/index level; provider base is retained"
        ),
        "global": True,
    }

IMF_QUARTERLY_CATEGORIES: Dict[str, List[str]] = {
    "output": [
        "NGDP",
        "NGDP_NSA",
        "NGDP_R",
        "NGDP_R_NSA",
        "PRODUCTION_INDEX",
        "PRODUCTION_MANUFACTURING_INDEX",
        "PRODUCTION_CONSTRUCTION_INDEX",
        "PRODUCTION_ELECTRICITY_INDEX",
        "PRODUCTION_MINING_INDEX",
        "PRODUCTION_MINING_CRUDE_OIL_INDEX",
    ],
    "national_accounts_components": [
        concept for concept in IMF_QUARTERLY_SERIES if concept.startswith("QNEA_")
    ],
    "prices": [
        "PCPI",
        *[f"PCPI_{item}" for item in IMF_CPI_COMPONENTS],
        "PPI_INDEX",
        "PPI_YOY",
        "WPI_INDEX",
    ],
    "labour": [
        "LUR",
        "LE",
        "LABOR_FORCE_PERSONS",
        "UNEMPLOYED_PERSONS",
        "IMF_WAGE_RATE_INDEX",
    ],
    "trade": [
        "MG",
        "XG",
        "IMPORT_GOODS_VOLUME_INDEX",
        "EXPORT_GOODS_VOLUME_INDEX",
        "IMPORT_GOODS_PRICE_INDEX",
        "EXPORT_GOODS_PRICE_INDEX",
    ],
    "fiscal": [
        "GGR",
        "GGX",
        "GGXCNL",
        "GG_DEBT_GROSS_XDC",
        *IMF_QGFS_COMPONENTS,
        *IMF_QGFS_STOCKS,
    ],
    "external": [
        "BCA_USD",
        "BOP_CAPITAL_ACCOUNT_BALANCE_USD",
        "BOP_FINANCIAL_ACCOUNT_BALANCE_USD",
        *IMF_BOP_COMPONENTS,
    ],
    "exchange_rates": ["REER_IX", "REER_ULC_IX", "NEER_IX", "FX_XDC_USD"],
    "monetary": [
        "CB_POLICY_RATE",
        "BROAD_MONEY",
        "IMF_ODC_PRIVATE_CLAIMS_XDC",
        "IMF_CENTRAL_BANK_TOTAL_ASSETS_XDC",
    ],
    "financial_balance_sheets": [
        "IMF_HOUSEHOLD_DEBT_STOCK_XDC",
        "IMF_HOUSEHOLD_TOTAL_LIABILITIES_XDC",
        "IMF_HOUSEHOLD_FINANCIAL_ASSETS_XDC",
        "IMF_HOUSEHOLD_NONFINANCIAL_ASSETS_XDC",
        "IMF_HOUSEHOLD_TOTAL_ASSETS_XDC",
        "IMF_HOUSEHOLD_LOAN_LIABILITIES_XDC",
        "IMF_NFC_DEBT_STOCK_XDC",
        "IMF_NFC_TOTAL_LIABILITIES_XDC",
        "IMF_NFC_FINANCIAL_ASSETS_XDC",
        "IMF_NFC_NONFINANCIAL_ASSETS_XDC",
        "IMF_NFC_TOTAL_ASSETS_XDC",
        "IMF_NFC_DEBT_SECURITIES_LIABILITIES_XDC",
        "IMF_NFC_LOAN_LIABILITIES_XDC",
        "IMF_HOUSEHOLD_CURRENCY_DEPOSITS_ASSETS_XDC",
        "IMF_HOUSEHOLD_DEBT_SECURITIES_ASSETS_XDC",
        "IMF_HOUSEHOLD_LOANS_ASSETS_XDC",
        "IMF_HOUSEHOLD_EQUITY_FUND_SHARES_ASSETS_XDC",
        "IMF_HOUSEHOLD_OTHER_FINANCIAL_ASSETS_XDC",
        "IMF_NFC_CURRENCY_DEPOSITS_ASSETS_XDC",
        "IMF_NFC_DEBT_SECURITIES_ASSETS_XDC",
        "IMF_NFC_EQUITY_FUND_SHARES_ASSETS_XDC",
        "IMF_NFC_OTHER_FINANCIAL_ASSETS_XDC",
        "IMF_NFC_EQUITY_STOCK_XDC",
        "IMF_HOUSEHOLD_DEBT_TO_GDP_PCT",
        "IMF_HOUSEHOLD_DEBT_SERVICE_TO_INCOME_PCT",
        "IMF_NFC_DEBT_TO_EQUITY_PCT",
    ],
    "commodities": list(_COMMODITIES),
}

IMF_QUARTERLY_DEFAULT_CONCEPTS: List[str] = [
    # Default one nominal/seasonal-adjustment choice per analytical role:
    # NSA nominal GDP supports current-account and debt ratios; SA real GDP
    # is the default business-cycle level. SA nominal GDP and NSA real GDP
    # remain explicitly selectable alternatives.
    "NGDP_NSA",
    "NGDP_R",
    *[
        f"QNEA_{transaction}_{price}_SA"
        for transaction in IMF_QNEA_COMPONENTS
        if transaction != "P3_S14"
        for price in ("REAL", "NOMINAL")
    ],
    "PCPI",
    # Component indexes are optional; they are fetchable across the sampled
    # target areas but increase model breadth and can be selected independently.
    "PPI_INDEX",
    "LUR",
    "CB_POLICY_RATE",
    "BROAD_MONEY",
    "IMF_ODC_PRIVATE_CLAIMS_XDC",
    "IMF_CENTRAL_BANK_TOTAL_ASSETS_XDC",
    "IMF_HOUSEHOLD_DEBT_STOCK_XDC",
    "IMF_NFC_DEBT_STOCK_XDC",
    "IMF_NFC_EQUITY_STOCK_XDC",
    "PRODUCTION_INDEX",
    "MG",
    "XG",
    "GGR",
    "GGX",
    "GGXCNL",
    "BCA_USD",
    "REER_IX",
    "NEER_IX",
    "FX_XDC_USD",
    "POILBRE",
    "PCOPP",
]

IMF_QUARTERLY_AGGREGATION_RULES: Dict[str, str] = {
    concept: (
        "sum"
        if spec["kind"] == "flow"
        else "last"
        if spec["kind"] == "stock"
        else "mean"
    )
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
    "CB_POLICY_RATE": 1,
    "BROAD_MONEY": 1,
    "IMF_ODC_PRIVATE_CLAIMS_XDC": 1,
    "IMF_CENTRAL_BANK_TOTAL_ASSETS_XDC": 1,
    "IMF_HOUSEHOLD_DEBT_STOCK_XDC": 1,
    "IMF_NFC_DEBT_STOCK_XDC": 1,
    "IMF_NFC_EQUITY_STOCK_XDC": 1,
    "IMF_HOUSEHOLD_DEBT_TO_GDP_PCT": 1,
    "IMF_HOUSEHOLD_DEBT_SERVICE_TO_INCOME_PCT": 1,
    "IMF_NFC_DEBT_TO_EQUITY_PCT": 1,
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
    "IMF_QUARTERLY_SDMX21_BASE_URL",
    "IMF_QUARTERLY_AGENCY",
    "IMF_QUARTERLY_FREQUENCY",
    "IMF_QUARTERLY_SERIES",
    "IMF_QNEA_COMPONENTS",
    "IMF_CPI_COMPONENTS",
    "IMF_QGFS_COMPONENTS",
    "IMF_QGFS_STOCKS",
    "IMF_BOP_COMPONENTS",
    "IMF_PCPS_RAW_PRICE_CODES",
    "IMF_PCPS_INDEX_CODES",
    "IMF_QUARTERLY_CATEGORIES",
    "IMF_QUARTERLY_DEFAULT_CONCEPTS",
    "IMF_QUARTERLY_AGGREGATION_RULES",
    "IMF_QUARTERLY_RELEASE_LAGS",
    "IMF_QUARTERLY_SOURCE_CONFIG",
]
