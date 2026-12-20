"""
Indicators Package for Macroeconomic Analysis.

This package contains all economic indicators organized by category.
"""

from macropy.indicators.indicators.growth import (
    GDPGrowthIndicator,
    IndustrialProductionIndicator,
    UnemploymentIndicator,
)
from macropy.indicators.indicators.inflation import (
    CoreInflationIndicator,
    CPIInflationIndicator,
    PPIInflationIndicator,
)
from macropy.indicators.indicators.interest_rates import (
    CreditSpreadsIndicator,
    FederalFundsRateIndicator,
    YieldCurveIndicator,
)

__all__ = [
    # Growth Indicators
    "GDPGrowthIndicator",
    "UnemploymentIndicator",
    "IndustrialProductionIndicator",
    # Inflation Indicators
    "CPIInflationIndicator",
    "CoreInflationIndicator",
    "PPIInflationIndicator",
    # Interest Rate Indicators
    "FederalFundsRateIndicator",
    "YieldCurveIndicator",
    "CreditSpreadsIndicator",
]
