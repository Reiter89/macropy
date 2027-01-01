"""Configured Yahoo Finance equity and bond market series."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MARKET_SERIES", "MarketSeriesSpec"]


@dataclass(frozen=True)
class MarketSeriesSpec:
    """Provider symbol plus exposure metadata for a daily market series."""

    code: str
    label: str
    provider_symbol: str
    asset_class: str
    instrument_type: str
    exposure_area: str
    region: str
    price_basis: str
    description: str
    sector: str = ""
    bond_segment: str = ""
    credit_quality: str = ""
    maturity_band: str = ""
    quote_currency: str = ""
    currency_hedged: bool | None = None
    underlying_index: str = ""


def _equity_index(
    code: str,
    label: str,
    symbol: str,
    area: str,
    region: str,
    currency: str,
    *,
    description: str | None = None,
) -> MarketSeriesSpec:
    return MarketSeriesSpec(
        code=code,
        label=label,
        provider_symbol=symbol,
        asset_class="equity",
        instrument_type="index",
        exposure_area=area,
        region=region,
        price_basis="provider price-index close",
        quote_currency=currency,
        underlying_index=label,
        description=description or f"Daily {label} index level in index points.",
    )


def _etf(
    code: str,
    label: str,
    symbol: str,
    asset_class: str,
    area: str,
    region: str,
    currency: str,
    *,
    description: str,
    sector: str = "",
    bond_segment: str = "",
    credit_quality: str = "",
    maturity_band: str = "",
    currency_hedged: bool | None = None,
    underlying_index: str = "",
) -> MarketSeriesSpec:
    return MarketSeriesSpec(
        code=code,
        label=label,
        provider_symbol=symbol,
        asset_class=asset_class,
        instrument_type="ETF proxy",
        exposure_area=area,
        region=region,
        price_basis="split and distribution adjusted ETF close",
        description=description,
        sector=sector,
        bond_segment=bond_segment,
        credit_quality=credit_quality,
        maturity_band=maturity_band,
        quote_currency=currency,
        currency_hedged=currency_hedged,
        underlying_index=underlying_index,
    )


_EQUITY_SERIES = (
    _etf(
        "WORLD_DEVELOPED_IWDA",
        "MSCI World developed-market ETF",
        "IWDA.AS",
        "equity",
        "WORLD_DEVELOPED",
        "Global developed markets",
        "EUR",
        description="FinancePy's developed-market global equity benchmark ETF.",
        underlying_index="MSCI World",
    ),
    _etf(
        "GLOBAL_ALL_COUNTRY_ACWI",
        "MSCI ACWI ETF",
        "ACWI",
        "equity",
        "GLOBAL_ALL_COUNTRY",
        "Global developed and emerging markets",
        "USD",
        description="Global developed and emerging-market equity ETF proxy.",
        underlying_index="MSCI ACWI",
    ),
    _equity_index("US_SP500", "S&P 500", "^GSPC", "US", "North America", "USD"),
    _equity_index(
        "CANADA_SPTSX", "S&P/TSX Composite", "^GSPTSE", "CA", "North America", "CAD"
    ),
    _equity_index("MEXICO_IPC", "S&P/BMV IPC", "^MXX", "MX", "Latin America", "MXN"),
    _equity_index(
        "EURO_STOXX_50", "EURO STOXX 50", "^STOXX50E", "EU", "Euro area", "EUR"
    ),
    _equity_index("GERMANY_DAX", "DAX", "^GDAXI", "DE", "Euro area", "EUR"),
    _equity_index("FRANCE_CAC40", "CAC 40", "^FCHI", "FR", "Euro area", "EUR"),
    _equity_index("ITALY_FTSE_MIB", "FTSE MIB", "FTSEMIB.MI", "IT", "Euro area", "EUR"),
    _equity_index("SPAIN_IBEX35", "IBEX 35", "^IBEX", "ES", "Euro area", "EUR"),
    _equity_index("NETHERLANDS_AEX", "AEX", "^AEX", "NL", "Euro area", "EUR"),
    _equity_index("UK_FTSE100", "FTSE 100", "^FTSE", "GB", "Europe", "GBP"),
    _equity_index("SWISS_SMI", "Swiss Market Index", "^SSMI", "CH", "Europe", "CHF"),
    _equity_index(
        "JAPAN_NIKKEI225", "Nikkei 225", "^N225", "JP", "Asia Pacific", "JPY"
    ),
    _equity_index(
        "CHINA_SHANGHAI_COMPOSITE",
        "Shanghai Composite",
        "000001.SS",
        "CN",
        "Asia Pacific",
        "CNY",
    ),
    _equity_index(
        "HONG_KONG_HANG_SENG", "Hang Seng Index", "^HSI", "HK", "Asia Pacific", "HKD"
    ),
    _equity_index("INDIA_NIFTY50", "NIFTY 50", "^NSEI", "IN", "Asia Pacific", "INR"),
    _equity_index("INDIA_SENSEX", "BSE SENSEX", "^BSESN", "IN", "Asia Pacific", "INR"),
    _equity_index(
        "SOUTH_KOREA_KOSPI", "KOSPI Composite", "^KS11", "KR", "Asia Pacific", "KRW"
    ),
    _equity_index(
        "TAIWAN_TAIEX", "Taiwan Weighted Index", "^TWII", "TW", "Asia Pacific", "TWD"
    ),
    _equity_index(
        "SINGAPORE_STI", "Straits Times Index", "^STI", "SG", "Asia Pacific", "SGD"
    ),
    _equity_index(
        "AUSTRALIA_ASX200", "S&P/ASX 200", "^AXJO", "AU", "Asia Pacific", "AUD"
    ),
    _equity_index(
        "NEW_ZEALAND_NZX50", "S&P/NZX 50", "^NZ50", "NZ", "Asia Pacific", "NZD"
    ),
    _equity_index("BRAZIL_BOVESPA", "Ibovespa", "^BVSP", "BR", "Latin America", "BRL"),
)

_US_SECTOR_ETFS = (
    ("COMMUNICATION_SERVICES", "Communication services", "XLC"),
    ("CONSUMER_DISCRETIONARY", "Consumer discretionary", "XLY"),
    ("CONSUMER_STAPLES", "Consumer staples", "XLP"),
    ("ENERGY", "Energy", "XLE"),
    ("FINANCIALS", "Financials", "XLF"),
    ("HEALTH_CARE", "Health care", "XLV"),
    ("INDUSTRIALS", "Industrials", "XLI"),
    ("MATERIALS", "Materials", "XLB"),
    ("REAL_ESTATE", "Real estate", "XLRE"),
    ("INFORMATION_TECHNOLOGY", "Information technology", "XLK"),
    ("UTILITIES", "Utilities", "XLU"),
)
_SECTOR_SERIES = tuple(
    _etf(
        f"US_SECTOR_{code}",
        f"US {label} sector ETF",
        symbol,
        "equity",
        "US",
        "United States",
        "USD",
        description=f"US large-cap {label.lower()} sector ETF proxy.",
        sector=label,
        underlying_index=f"S&P 500 {label}",
    )
    for code, label, symbol in _US_SECTOR_ETFS
)

_BOND_SERIES = (
    _etf(
        "GLOBAL_AGGREGATE_BNDW",
        "Vanguard Total World Bond ETF",
        "BNDW",
        "bond",
        "GLOBAL",
        "Global",
        "USD",
        description="Global investment-grade aggregate bond ETF proxy, USD hedged.",
        bond_segment="aggregate",
        credit_quality="investment grade",
        maturity_band="broad",
        currency_hedged=True,
        underlying_index="Bloomberg Global Aggregate / U.S. Aggregate blend",
    ),
    _etf(
        "US_AGGREGATE_AGG",
        "iShares Core U.S. Aggregate Bond ETF",
        "AGG",
        "bond",
        "US",
        "United States",
        "USD",
        description="Broad US investment-grade bond ETF proxy.",
        bond_segment="aggregate",
        credit_quality="investment grade",
        maturity_band="broad",
        underlying_index="Bloomberg US Aggregate Bond Index",
    ),
    _etf(
        "US_GOVERNMENT_GOVT",
        "iShares U.S. Treasury Bond ETF",
        "GOVT",
        "bond",
        "US",
        "United States",
        "USD",
        description="Broad US Treasury maturity-range ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="1-30 years",
    ),
    _etf(
        "US_TREASURY_SHORT_SHY",
        "iShares 1-3 Year Treasury Bond ETF",
        "SHY",
        "bond",
        "US",
        "United States",
        "USD",
        description="Short-duration US Treasury ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="1-3 years",
    ),
    _etf(
        "US_TREASURY_INTERMEDIATE_IEF",
        "iShares 7-10 Year Treasury Bond ETF",
        "IEF",
        "bond",
        "US",
        "United States",
        "USD",
        description="Intermediate-duration US Treasury ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="7-10 years",
    ),
    _etf(
        "US_TREASURY_LONG_TLT",
        "iShares 20+ Year Treasury Bond ETF",
        "TLT",
        "bond",
        "US",
        "United States",
        "USD",
        description="Long-duration US Treasury ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="20+ years",
    ),
    _etf(
        "US_TIPS_TIP",
        "iShares TIPS Bond ETF",
        "TIP",
        "bond",
        "US",
        "United States",
        "USD",
        description="US inflation-linked Treasury ETF proxy.",
        bond_segment="inflation-linked sovereign",
        credit_quality="government",
        maturity_band="broad",
    ),
    _etf(
        "US_CORPORATE_IG_LQD",
        "iShares iBoxx $ Investment Grade Corporate Bond ETF",
        "LQD",
        "bond",
        "US",
        "United States",
        "USD",
        description="US dollar investment-grade corporate bond ETF proxy.",
        bond_segment="corporate",
        credit_quality="investment grade",
        maturity_band="broad",
        underlying_index="Markit iBoxx USD Liquid Investment Grade Index",
    ),
    _etf(
        "US_CORPORATE_HIGH_YIELD_HYG",
        "iShares iBoxx $ High Yield Corporate Bond ETF",
        "HYG",
        "bond",
        "US",
        "United States",
        "USD",
        description="US dollar high-yield corporate bond ETF proxy.",
        bond_segment="corporate",
        credit_quality="high yield",
        maturity_band="broad",
    ),
    _etf(
        "EM_SOVEREIGN_USD_EMB",
        "iShares J.P. Morgan USD Emerging Markets Bond ETF",
        "EMB",
        "bond",
        "EM",
        "Emerging markets",
        "USD",
        description="US dollar-denominated emerging-market sovereign bond ETF proxy.",
        bond_segment="sovereign",
        credit_quality="emerging markets",
        maturity_band="broad",
        underlying_index="J.P. Morgan EMBI Global Core Index",
    ),
    _etf(
        "US_MORTGAGE_MBB",
        "iShares MBS ETF",
        "MBB",
        "bond",
        "US",
        "United States",
        "USD",
        description="US mortgage-backed securities ETF proxy.",
        bond_segment="mortgage-backed",
        credit_quality="agency mortgage-backed securities",
        maturity_band="broad",
    ),
    _etf(
        "US_MUNICIPAL_MUB",
        "iShares National Muni Bond ETF",
        "MUB",
        "bond",
        "US",
        "United States",
        "USD",
        description="US investment-grade municipal bond ETF proxy.",
        bond_segment="municipal",
        credit_quality="investment grade",
        maturity_band="broad",
    ),
    _etf(
        "UK_GILTS_IGLT",
        "iShares Core UK Gilts UCITS ETF",
        "IGLT.L",
        "bond",
        "GB",
        "United Kingdom",
        "GBP",
        description="UK government gilt ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="broad",
    ),
    _etf(
        "JAPAN_GOVERNMENT_2510",
        "NEXT FUNDS Japan Bond ETF",
        "2510.T",
        "bond",
        "JP",
        "Japan",
        "JPY",
        description="Japanese government bond ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="broad",
    ),
    _etf(
        "CHINA_BOND_CBON",
        "VanEck China Bond ETF",
        "CBON",
        "bond",
        "CN",
        "China",
        "USD",
        description="China domestic bond ETF proxy listed in the United States.",
        bond_segment="aggregate",
        credit_quality="mixed",
        maturity_band="broad",
    ),
    _etf(
        "CANADA_GOVERNMENT_XGB",
        "iShares Canadian Government Bond Index ETF",
        "XGB.TO",
        "bond",
        "CA",
        "Canada",
        "CAD",
        description="Canadian government bond ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="broad",
    ),
    _etf(
        "AUSTRALIA_GOVERNMENT_AGVT",
        "BetaShares Australian Government Bond ETF",
        "AGVT.AX",
        "bond",
        "AU",
        "Australia",
        "AUD",
        description="Australian government bond ETF proxy.",
        bond_segment="sovereign",
        credit_quality="government",
        maturity_band="broad",
    ),
)

MARKET_SERIES: tuple[MarketSeriesSpec, ...] = (
    *_EQUITY_SERIES,
    *_SECTOR_SERIES,
    *_BOND_SERIES,
)

_symbols = [spec.provider_symbol.upper() for spec in MARKET_SERIES]
_codes = [spec.code for spec in MARKET_SERIES]
if len(_symbols) != len(set(_symbols)) or len(_codes) != len(set(_codes)):
    raise ValueError("Yahoo market-series codes and provider symbols must be unique.")
