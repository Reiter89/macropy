"""
Macroeconomic Analysis Module for MacroPy.

This module provides comprehensive macroeconomic analysis capabilities for top-down
investment analysis, including economic indicators, business cycle assessment,
and monetary policy impact evaluation.

Main Components:
    MacroeconomicAnalyzer: Main macroeconomic analysis class

Economic Indicators:
    Growth: GDP, Industrial Production, Employment
    Inflation: CPI, PPI, Core PCE, Wage Growth
    Interest Rates: Federal Funds, Yield Curves, Credit Spreads
    Currency: Exchange Rates, Real Effective Exchange Rate

Business Cycle Analysis:
    Phase Identification: Expansion, Peak, Contraction, Trough
    Leading Indicators: Yield Curve, Consumer Confidence
    Coincident Indicators: GDP, Employment
    Lagging Indicators: Unemployment, Corporate Profits

Monetary Policy Assessment:
    Policy Stance: Accommodative, Neutral, Restrictive
    Rate Path Analysis: Expected rate changes
    Central Bank Communications: Hawkish/Dovish sentiment

Asset Class Implications:
    Equities: Growth vs Value, Sector Rotation
    Fixed Income: Duration, Credit Risk
    Currencies: Relative Strength
    Commodities: Inflation Hedging

Example Usage:
    ```python
    from macropy.analysis.indicators import MacroeconomicAnalyzer

    # Initialize with economic data
    macro_data = {
        'gdp_growth': 2.5,
        'unemployment_rate': 3.8,
        'inflation_rate': 2.1,
        'federal_funds_rate': 3.25,
        'yield_curve_data': yield_curve_df
    }

    analyzer = MacroeconomicAnalyzer(macro_data)

    # Get comprehensive macroeconomic analysis
    results = analyzer.process_all(macro_data)

    # Get business cycle assessment
    cycle_phase = analyzer.analyze('business_cycle_analysis')
    ```
"""

from macropy.analysis.indicators.analyzer import MacroeconomicAnalyzer
from macropy.analysis.indicators.base import (
    BaseEconomicIndicator,
    BaseMacroeconomicAnalysis,
    BusinessCyclePhase,
    EconomicIndicatorType,
    MacroeconomicResult,
    MonetaryPolicyStance,
)

__all__ = [
    "MacroeconomicAnalyzer",
    "MacroeconomicResult",
    "BaseEconomicIndicator",
    "BaseMacroeconomicAnalysis",
    "BusinessCyclePhase",
    "EconomicIndicatorType",
    "MonetaryPolicyStance",
]
