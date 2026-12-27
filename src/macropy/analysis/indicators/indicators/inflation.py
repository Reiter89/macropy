"""
Inflation-related Economic Indicators.

This module implements economic indicators related to inflation and price levels,
including CPI, PPI, core measures, and wage inflation.
"""

from typing import Any, Dict

import pandas as pd

from macropy.analysis.indicators.base import (
    BaseEconomicIndicator,
    EconomicIndicatorType,
    MacroeconomicResult,
    validate_economic_time_series,
    validate_economic_value,
)


class CPIInflationIndicator(BaseEconomicIndicator):
    """
    Consumer Price Index Inflation Indicator.

    Measures consumer price inflation through CPI changes.
    Key lagging indicator for monetary policy and purchasing power.
    """

    def __init__(self):
        super().__init__(
            name="CPI Inflation",
            description="Consumer Price Index inflation rate (annualized)",
            indicator_type=EconomicIndicatorType.LAGGING,
        )
        self.set_parameters(
            target_inflation=2.0,  # Fed target
            annualization_factor=12,  # For monthly data
            trend_periods=12,
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate CPI inflation data."""
        return validate_economic_value(
            data, "cpi_inflation"
        ) or validate_economic_time_series(data, "cpi_data", min_periods=2)

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate CPI inflation analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for CPI Inflation calculation")

        # Calculate inflation rate
        if "cpi_inflation" in data:
            inflation_rate = data["cpi_inflation"]
        else:
            cpi_data = pd.Series(data["cpi_data"])
            inflation_rate = (
                ((cpi_data.iloc[-1] / cpi_data.iloc[-2]) - 1)
                * self.parameters["annualization_factor"]
                * 100
            )

        target = self.parameters["target_inflation"]

        # Interpret inflation level
        if inflation_rate > target + 2.0:
            interpretation = "High inflation - significantly above target"
            impact_direction = "negative"
            confidence = 0.9
        elif inflation_rate > target + 1.0:
            interpretation = "Elevated inflation - above target range"
            impact_direction = "negative"
            confidence = 0.8
        elif inflation_rate > target - 0.5:
            interpretation = "Moderate inflation - near target"
            impact_direction = "neutral"
            confidence = 0.7
        elif inflation_rate > 0:
            interpretation = "Low inflation - below target"
            impact_direction = "neutral"
            confidence = 0.6
        else:
            interpretation = "Deflation - negative price growth"
            impact_direction = "negative"
            confidence = 0.8

        # Asset class implications
        if inflation_rate > target + 1.5:
            asset_implications = {
                "equities": "negative - margin pressure, higher discount rates",
                "bonds": "negative - real return erosion",
                "commodities": "positive - inflation hedge",
                "real_estate": "positive - tangible asset hedge",
            }
        elif inflation_rate < target - 1.0:
            asset_implications = {
                "equities": "mixed - lower growth but lower rates",
                "bonds": "positive - real return protection",
                "commodities": "negative - deflationary pressure",
                "currencies": "negative - monetary accommodation likely",
            }
        else:
            asset_implications = {
                "equities": "neutral - balanced inflation environment",
                "bonds": "neutral - stable real returns",
                "commodities": "neutral - moderate price pressures",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=inflation_rate,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"Inflation at {inflation_rate:.1f}% vs target {target:.1f}%",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "target_inflation": target,
                "inflation_gap": inflation_rate - target,
                "parameters": self.parameters,
            },
        )


class CoreInflationIndicator(BaseEconomicIndicator):
    """
    Core Inflation Indicator.

    Measures underlying inflation trend excluding volatile food and energy.
    Preferred measure for monetary policy assessment.
    """

    def __init__(self):
        super().__init__(
            name="Core Inflation",
            description="Core inflation rate excluding food and energy",
            indicator_type=EconomicIndicatorType.LAGGING,
        )
        self.set_parameters(
            target_inflation=2.0, annualization_factor=12, trend_periods=12
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate core inflation data."""
        return validate_economic_value(
            data, "core_inflation"
        ) or validate_economic_time_series(data, "core_cpi_data", min_periods=2)

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate core inflation analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for Core Inflation calculation")

        # Calculate core inflation rate
        if "core_inflation" in data:
            core_inflation = data["core_inflation"]
        else:
            core_data = pd.Series(data["core_cpi_data"])
            core_inflation = (
                ((core_data.iloc[-1] / core_data.iloc[-2]) - 1)
                * self.parameters["annualization_factor"]
                * 100
            )

        target = self.parameters["target_inflation"]

        # Interpret core inflation (typically more stable than headline)
        if core_inflation > target + 1.0:
            interpretation = "Persistent inflation pressure - above target"
            impact_direction = "negative"
            confidence = 0.9
        elif core_inflation > target + 0.5:
            interpretation = "Moderate inflation pressure - slightly elevated"
            impact_direction = "neutral"
            confidence = 0.7
        elif core_inflation > target - 0.5:
            interpretation = "Stable inflation - near target"
            impact_direction = "positive"
            confidence = 0.8
        elif core_inflation > 1.0:
            interpretation = "Low inflation - below target but positive"
            impact_direction = "neutral"
            confidence = 0.6
        else:
            interpretation = "Very low inflation - potential deflationary risk"
            impact_direction = "negative"
            confidence = 0.7

        # Asset class implications (core inflation is key for Fed policy)
        if core_inflation > target + 0.5:
            asset_implications = {
                "bonds": "negative - higher rate expectations",
                "equities": "negative - tightening policy risk",
                "currencies": "positive - hawkish central bank",
            }
        elif core_inflation < target - 0.5:
            asset_implications = {
                "bonds": "positive - accommodative policy likely",
                "equities": "positive - supportive monetary policy",
                "currencies": "negative - dovish central bank",
            }
        else:
            asset_implications = {
                "bonds": "neutral - stable policy expectations",
                "equities": "positive - goldilocks inflation",
                "currencies": "neutral - balanced policy stance",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=core_inflation,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"Core inflation at {core_inflation:.1f}% indicates underlying price pressure",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "target_inflation": target,
                "core_inflation_gap": core_inflation - target,
                "parameters": self.parameters,
            },
        )


class PPIInflationIndicator(BaseEconomicIndicator):
    """
    Producer Price Index Inflation Indicator.

    Measures inflation at the producer level.
    Leading indicator for consumer price pressures.
    """

    def __init__(self):
        super().__init__(
            name="PPI Inflation",
            description="Producer Price Index inflation rate",
            indicator_type=EconomicIndicatorType.LEADING,
        )
        self.set_parameters(annualization_factor=12, trend_periods=12)

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate PPI inflation data."""
        return validate_economic_value(
            data, "ppi_inflation"
        ) or validate_economic_time_series(data, "ppi_data", min_periods=2)

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate PPI inflation analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for PPI Inflation calculation")

        # Calculate PPI inflation rate
        if "ppi_inflation" in data:
            ppi_inflation = data["ppi_inflation"]
        else:
            ppi_data = pd.Series(data["ppi_data"])
            ppi_inflation = (
                ((ppi_data.iloc[-1] / ppi_data.iloc[-2]) - 1)
                * self.parameters["annualization_factor"]
                * 100
            )

        # Interpret PPI inflation (leading indicator)
        if ppi_inflation > 5.0:
            interpretation = "Strong producer price pressure - future CPI risk"
            impact_direction = "negative"
            confidence = 0.8
        elif ppi_inflation > 2.0:
            interpretation = (
                "Moderate producer price growth - potential CPI pass-through"
            )
            impact_direction = "neutral"
            confidence = 0.7
        elif ppi_inflation > 0:
            interpretation = "Mild producer price growth - limited CPI pressure"
            impact_direction = "neutral"
            confidence = 0.6
        else:
            interpretation = "Producer price deflation - disinflationary pipeline"
            impact_direction = "positive"
            confidence = 0.7

        # Asset class implications (forward-looking for inflation)
        if ppi_inflation > 4.0:
            asset_implications = {
                "equities": "negative - future margin pressure",
                "bonds": "negative - inflation expectations",
                "commodities": "positive - price momentum",
            }
        elif ppi_inflation < -2.0:
            asset_implications = {
                "equities": "positive - margin relief ahead",
                "bonds": "positive - disinflationary trend",
                "commodities": "negative - deflationary pressure",
            }
        else:
            asset_implications = {
                "equities": "neutral - stable cost environment",
                "bonds": "neutral - balanced inflation outlook",
                "commodities": "neutral - moderate price pressures",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=ppi_inflation,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"PPI inflation at {ppi_inflation:.1f}% signals future consumer price trends",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "leading_indicator_significance": "Leads CPI by 1-3 months typically",
                "parameters": self.parameters,
            },
        )
