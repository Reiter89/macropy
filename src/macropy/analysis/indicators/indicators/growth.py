"""
Growth-related Economic Indicators.

This module implements economic indicators related to economic growth,
including GDP, industrial production, employment metrics, and productivity measures.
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


class GDPGrowthIndicator(BaseEconomicIndicator):
    """
    GDP Growth Rate Indicator.

    Measures the rate of economic growth through Gross Domestic Product changes.
    Key coincident indicator of economic health and business cycle position.
    """

    def __init__(self):
        super().__init__(
            name="GDP Growth",
            description="Gross Domestic Product growth rate (annualized)",
            indicator_type=EconomicIndicatorType.COINCIDENT,
        )
        self.set_parameters(
            annualization_factor=4,  # For quarterly data
            trend_periods=8,  # 2 years of quarterly data for trend
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate GDP data."""
        return validate_economic_value(
            data, "gdp_growth"
        ) or validate_economic_time_series(data, "gdp_data", min_periods=2)

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate GDP growth analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for GDP Growth calculation")

        # Use provided growth rate or calculate from GDP data
        if "gdp_growth" in data:
            growth_rate = data["gdp_growth"]
        else:
            gdp_data = (
                pd.Series(data["gdp_data"])
                if not isinstance(data["gdp_data"], pd.Series)
                else data["gdp_data"]
            )
            growth_rate = (
                ((gdp_data.iloc[-1] / gdp_data.iloc[-2]) - 1)
                * self.parameters["annualization_factor"]
                * 100
            )

        # Interpret growth rate
        if growth_rate > 4.0:
            interpretation = "Strong economic expansion - above-trend growth"
            impact_direction = "positive"
            confidence = 0.9
        elif growth_rate > 2.0:
            interpretation = "Moderate economic growth - near trend"
            impact_direction = "positive"
            confidence = 0.7
        elif growth_rate > 0:
            interpretation = "Weak economic growth - below trend"
            impact_direction = "neutral"
            confidence = 0.6
        else:
            interpretation = "Economic contraction - negative growth"
            impact_direction = "negative"
            confidence = 0.8

        # Asset class implications
        asset_implications = {}
        if growth_rate > 3.0:
            asset_implications = {
                "equities": "positive - cyclical sectors favored",
                "bonds": "negative - rising rate environment likely",
                "commodities": "positive - demand-driven pricing",
                "currencies": "positive - economic strength",
            }
        elif growth_rate < 0:
            asset_implications = {
                "equities": "negative - earnings pressure",
                "bonds": "positive - flight to quality",
                "commodities": "negative - weak demand",
                "currencies": "negative - economic weakness",
            }
        else:
            asset_implications = {
                "equities": "neutral - mixed sector impact",
                "bonds": "neutral - balanced outlook",
                "commodities": "neutral - stable demand",
                "currencies": "neutral - moderate fundamentals",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=growth_rate,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"GDP growth of {growth_rate:.1f}% indicates current economic momentum",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "calculation_method": "annualized_growth_rate",
                "data_frequency": data.get("frequency", "quarterly"),
                "parameters": self.parameters,
            },
        )


class UnemploymentIndicator(BaseEconomicIndicator):
    """
    Unemployment Rate Indicator.

    Measures labor market conditions through unemployment rate.
    Key lagging indicator that confirms economic trends.
    """

    def __init__(self):
        super().__init__(
            name="Unemployment Rate",
            description="Civilian unemployment rate",
            indicator_type=EconomicIndicatorType.LAGGING,
        )
        self.set_parameters(
            natural_rate=4.0,  # NAIRU estimate
            trend_periods=12,  # 1 year of monthly data
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate unemployment data."""
        return validate_economic_value(
            data, "unemployment_rate", min_value=0, max_value=25
        ) or validate_economic_time_series(data, "unemployment_data", min_periods=2)

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate unemployment rate analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for Unemployment calculation")

        # Use provided rate or latest from time series
        if "unemployment_rate" in data:
            unemployment_rate = data["unemployment_rate"]
        else:
            unemployment_data = pd.Series(data["unemployment_data"])
            unemployment_rate = unemployment_data.iloc[-1]

        natural_rate = self.parameters["natural_rate"]

        # Interpret unemployment level
        if unemployment_rate < natural_rate - 1.0:
            interpretation = "Very tight labor market - below natural rate"
            impact_direction = "positive"
            confidence = 0.8
        elif unemployment_rate < natural_rate:
            interpretation = "Tight labor market - near full employment"
            impact_direction = "positive"
            confidence = 0.7
        elif unemployment_rate < natural_rate + 1.0:
            interpretation = "Moderate unemployment - near natural rate"
            impact_direction = "neutral"
            confidence = 0.6
        elif unemployment_rate < natural_rate + 3.0:
            interpretation = "Elevated unemployment - labor market slack"
            impact_direction = "negative"
            confidence = 0.7
        else:
            interpretation = "High unemployment - significant labor market distress"
            impact_direction = "negative"
            confidence = 0.9

        # Asset class implications
        if unemployment_rate < natural_rate:
            asset_implications = {
                "equities": "positive - consumer spending strength",
                "bonds": "negative - wage inflation pressure",
                "currencies": "positive - economic strength",
            }
        elif unemployment_rate > natural_rate + 2.0:
            asset_implications = {
                "equities": "negative - weak consumer demand",
                "bonds": "positive - disinflationary pressure",
                "currencies": "negative - economic weakness",
            }
        else:
            asset_implications = {
                "equities": "neutral - balanced labor market",
                "bonds": "neutral - stable inflation outlook",
                "currencies": "neutral - moderate fundamentals",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=unemployment_rate,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"Unemployment at {unemployment_rate:.1f}% vs natural rate {natural_rate:.1f}%",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "natural_rate_assumption": natural_rate,
                "unemployment_gap": unemployment_rate - natural_rate,
                "parameters": self.parameters,
            },
        )


class IndustrialProductionIndicator(BaseEconomicIndicator):
    """
    Industrial Production Indicator.

    Measures manufacturing and industrial activity.
    Key coincident indicator of economic activity and business investment.
    """

    def __init__(self):
        super().__init__(
            name="Industrial Production",
            description="Industrial production growth rate",
            indicator_type=EconomicIndicatorType.COINCIDENT,
        )
        self.set_parameters(
            annualization_factor=12, trend_periods=12  # For monthly data
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate industrial production data."""
        return validate_economic_value(
            data, "industrial_production_growth"
        ) or validate_economic_time_series(
            data, "industrial_production_data", min_periods=2
        )

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate industrial production analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for Industrial Production calculation")

        # Calculate growth rate
        if "industrial_production_growth" in data:
            production_growth = data["industrial_production_growth"]
        else:
            production_data = pd.Series(data["industrial_production_data"])
            production_growth = (
                ((production_data.iloc[-1] / production_data.iloc[-2]) - 1)
                * self.parameters["annualization_factor"]
                * 100
            )

        # Interpret production growth
        if production_growth > 5.0:
            interpretation = (
                "Strong industrial expansion - robust manufacturing activity"
            )
            impact_direction = "positive"
            confidence = 0.8
        elif production_growth > 2.0:
            interpretation = "Moderate industrial growth - steady manufacturing"
            impact_direction = "positive"
            confidence = 0.7
        elif production_growth > 0:
            interpretation = "Weak industrial growth - sluggish manufacturing"
            impact_direction = "neutral"
            confidence = 0.6
        else:
            interpretation = "Industrial contraction - declining manufacturing"
            impact_direction = "negative"
            confidence = 0.8

        # Asset class implications
        if production_growth > 3.0:
            asset_implications = {
                "equities": "positive - especially industrial/materials sectors",
                "commodities": "positive - industrial demand",
                "currencies": "positive - economic strength",
            }
        elif production_growth < -2.0:
            asset_implications = {
                "equities": "negative - industrial sector headwinds",
                "commodities": "negative - weak industrial demand",
                "currencies": "negative - manufacturing weakness",
            }
        else:
            asset_implications = {
                "equities": "neutral - mixed industrial outlook",
                "commodities": "neutral - stable demand",
                "currencies": "neutral - moderate activity",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=production_growth,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"Industrial production growth of {production_growth:.1f}% reflects manufacturing cycle",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "calculation_method": "annualized_growth_rate",
                "data_frequency": data.get("frequency", "monthly"),
                "parameters": self.parameters,
            },
        )
