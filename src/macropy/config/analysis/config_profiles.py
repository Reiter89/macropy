"""Analytical feature profiles for economic models and dashboards.

Profiles select concepts from the unified panel; they never select providers.
"""

from __future__ import annotations

FEATURE_PROFILES: dict[str, tuple[str, ...]] = {
    "core_cycle": (
        "NGDP_R_YOY_PCH",
        "PCPI_YOY_PCH",
        "LUR",
        "PRODUCTION_INDEX",
        "OECD_CLI",
        "BUSINESS_CONFIDENCE",
        "CONSUMER_CONFIDENCE",
    ),
    "financial_conditions": (
        "CB_POLICY_RATE",
        "MONEY_MARKET_RATE",
        "GOV_BOND_YIELD_LT",
        "YIELD_CURVE_SLOPE",
        "REAL_POLICY_RATE",
        "CREDIT_GAP",
        "DEBT_SERVICE_RATIO",
        "DSR_HOUSEHOLDS",
        "DSR_CORPORATES",
        "HOUSE_PRICE_REAL",
        "HOUSE_PRICE_NOMINAL",
        "REER",
        "NEER",
        "EQUITY_RETURN_QOQ",
        "EQUITY_DRAWDOWN_1Y",
        "EQUITY_VOLATILITY_1Y",
    ),
    "external_stress": (
        "BCA_NGDP_PCT",
        "REER",
        "NEER",
        "FX_XDC_USD",
        "MG",
        "XG",
        "POILBRE",
        "PCOPP",
    ),
}


def feature_profile(name: str) -> tuple[str, ...]:
    """Return a named analytical profile or raise a clear lookup error."""
    try:
        return FEATURE_PROFILES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown economic feature profile '{name}'.") from exc


__all__ = ["FEATURE_PROFILES", "feature_profile"]
