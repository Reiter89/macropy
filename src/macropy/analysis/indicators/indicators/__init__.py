"""
Indicators Package for Macroeconomic Analysis.

This package contains all economic indicators organized by category.
"""

from macropy.analysis.indicators.indicators.growth import (
    GDPGrowthIndicator,
    IndustrialProductionIndicator,
    UnemploymentIndicator,
)
from macropy.analysis.indicators.indicators.inflation import (
    CoreInflationIndicator,
    CPIInflationIndicator,
    PPIInflationIndicator,
)
from macropy.analysis.indicators.indicators.interest_rates import (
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
