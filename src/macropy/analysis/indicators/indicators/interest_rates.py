"""
Interest Rate and Monetary Policy Economic Indicators.

This module implements economic indicators related to interest rates, monetary policy,
and financial conditions including yield curves, credit spreads, and policy rates.
"""

from typing import Any, Dict

import pandas as pd

from macropy.analysis.indicators.base import (
    BaseEconomicIndicator,
    EconomicIndicatorType,
    MacroeconomicResult,
    MonetaryPolicyStance,
    assess_monetary_policy_stance,
    validate_economic_value,
)


class FederalFundsRateIndicator(BaseEconomicIndicator):
    """
    Federal Funds Rate Indicator.

    Measures the central bank's policy rate.
    Key tool for monetary policy transmission and financial conditions.
    """

    def __init__(self):
        super().__init__(
            name="Federal Funds Rate",
            description="Federal funds effective rate",
            indicator_type=EconomicIndicatorType.LEADING,
        )
        self.set_parameters(
            neutral_rate=2.5, inflation_target=2.0  # Long-run neutral rate estimate
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate federal funds rate data."""
        return validate_economic_value(
            data, "federal_funds_rate", min_value=0, max_value=20
        )

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate federal funds rate analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for Federal Funds Rate calculation")

        fed_funds_rate = data["federal_funds_rate"]
        neutral_rate = self.parameters["neutral_rate"]
        inflation_target = self.parameters["inflation_target"]

        # Assess monetary policy stance
        current_inflation = data.get("current_inflation")
        policy_stance = assess_monetary_policy_stance(
            fed_funds_rate, neutral_rate, inflation_target, current_inflation
        )

        # Real federal funds rate
        if current_inflation is not None:
            real_fed_funds = fed_funds_rate - current_inflation
        else:
            real_fed_funds = (
                fed_funds_rate - inflation_target
            )  # Assume target inflation

        # Interpret policy stance
        if policy_stance == MonetaryPolicyStance.ACCOMMODATIVE:
            interpretation = "Accommodative monetary policy - stimulative conditions"
            impact_direction = "positive"
            confidence = 0.8
        elif policy_stance == MonetaryPolicyStance.RESTRICTIVE:
            interpretation = "Restrictive monetary policy - tightening conditions"
            impact_direction = "negative"
            confidence = 0.8
        else:
            interpretation = "Neutral monetary policy - balanced conditions"
            impact_direction = "neutral"
            confidence = 0.7

        # Asset class implications
        if policy_stance == MonetaryPolicyStance.ACCOMMODATIVE:
            asset_implications = {
                "equities": "positive - lower discount rates, growth support",
                "bonds": "positive - duration play",
                "currencies": "negative - lower relative yield",
                "commodities": "positive - lower opportunity cost",
            }
        elif policy_stance == MonetaryPolicyStance.RESTRICTIVE:
            asset_implications = {
                "equities": "negative - higher discount rates, growth headwinds",
                "bonds": "negative - duration risk",
                "currencies": "positive - higher relative yield",
                "commodities": "negative - higher opportunity cost",
            }
        else:
            asset_implications = {
                "equities": "neutral - balanced monetary environment",
                "bonds": "neutral - stable rate environment",
                "currencies": "neutral - balanced policy stance",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value={
                "fed_funds_rate": fed_funds_rate,
                "real_fed_funds_rate": real_fed_funds,
                "policy_stance": policy_stance.value,
                "neutral_rate_gap": fed_funds_rate - neutral_rate,
            },
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"Fed funds at {fed_funds_rate:.2f}% - {policy_stance.value} policy stance",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "neutral_rate_assumption": neutral_rate,
                "real_rate": real_fed_funds,
                "policy_stance": policy_stance.value,
                "parameters": self.parameters,
            },
        )


class YieldCurveIndicator(BaseEconomicIndicator):
    """
    Yield Curve Indicator.

    Measures the shape and slope of the yield curve.
    Key leading indicator for recession risk and monetary policy effectiveness.
    """

    def __init__(self):
        super().__init__(
            name="Yield Curve",
            description="Yield curve shape and slope analysis",
            indicator_type=EconomicIndicatorType.LEADING,
        )
        self.set_parameters(
            short_maturity="2Y",  # Short-end of curve
            long_maturity="10Y",  # Long-end of curve
            inversion_threshold=-0.25,  # Basis points for inversion signal
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate yield curve data."""
        # Need either explicit spread or yield curve data
        return validate_economic_value(data, "yield_spread") or (
            "yield_curve_data" in data
            and isinstance(data["yield_curve_data"], (pd.DataFrame, dict))
        )

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate yield curve analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for Yield Curve calculation")

        # Calculate yield spread
        if "yield_spread" in data:
            yield_spread = data["yield_spread"]
        else:
            curve_data = data["yield_curve_data"]
            if isinstance(curve_data, dict):
                short_yield = curve_data.get(
                    self.parameters["short_maturity"], curve_data.get("2Y", 0)
                )
                long_yield = curve_data.get(
                    self.parameters["long_maturity"], curve_data.get("10Y", 0)
                )
            else:  # DataFrame
                short_yield = curve_data[self.parameters["short_maturity"]].iloc[-1]
                long_yield = curve_data[self.parameters["long_maturity"]].iloc[-1]

            yield_spread = long_yield - short_yield

        inversion_threshold = self.parameters["inversion_threshold"]

        # Interpret yield curve shape
        if yield_spread < inversion_threshold:
            interpretation = "Inverted yield curve - recession risk elevated"
            impact_direction = "negative"
            confidence = 0.9
        elif yield_spread < 0.5:
            interpretation = "Flat yield curve - economic uncertainty"
            impact_direction = "negative"
            confidence = 0.7
        elif yield_spread < 1.5:
            interpretation = "Normal yield curve - stable expectations"
            impact_direction = "neutral"
            confidence = 0.6
        else:
            interpretation = "Steep yield curve - growth expectations strong"
            impact_direction = "positive"
            confidence = 0.7

        # Asset class implications
        if yield_spread < 0:
            asset_implications = {
                "equities": "negative - recession risk, especially financials",
                "bonds": "mixed - flight to quality vs duration risk",
                "financials": "negative - net interest margin compression",
                "currencies": "negative - economic weakness signal",
            }
        elif yield_spread > 2.0:
            asset_implications = {
                "equities": "positive - growth expectations, financials benefit",
                "bonds": "negative - steepening pressure",
                "financials": "positive - net interest margin expansion",
                "currencies": "positive - growth expectations",
            }
        else:
            asset_implications = {
                "equities": "neutral - balanced curve environment",
                "bonds": "neutral - stable curve shape",
                "financials": "neutral - moderate margin environment",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value={
                "yield_spread": yield_spread,
                "curve_shape": "inverted" if yield_spread < 0 else "normal",
                "recession_signal": yield_spread < inversion_threshold,
            },
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact=f"Yield spread {yield_spread:.2f}% - curve {'inverted' if yield_spread < 0 else 'normal'}",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "curve_maturities": f"{self.parameters['short_maturity']}-{self.parameters['long_maturity']}",
                "inversion_threshold": inversion_threshold,
                "recession_indicator": yield_spread < inversion_threshold,
                "parameters": self.parameters,
            },
        )


class CreditSpreadsIndicator(BaseEconomicIndicator):
    """
    Credit Spreads Indicator.

    Measures credit risk premium and financial conditions.
    Key indicator of financial stress and risk appetite.
    """

    def __init__(self):
        super().__init__(
            name="Credit Spreads",
            description="Corporate credit spreads over treasuries",
            indicator_type=EconomicIndicatorType.COINCIDENT,
        )
        self.set_parameters(
            normal_ig_spread=1.0,  # Normal investment grade spread (%)
            normal_hy_spread=4.0,  # Normal high yield spread (%)
            stress_multiplier=2.0,  # Multiplier indicating stress
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate credit spreads data."""
        return (
            validate_economic_value(data, "investment_grade_spread", min_value=0)
            or validate_economic_value(data, "high_yield_spread", min_value=0)
            or validate_economic_value(data, "credit_spread", min_value=0)
        )

    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate credit spreads analysis."""
        if not self.validate_data(data):
            raise ValueError("Invalid data for Credit Spreads calculation")

        # Use available spread data
        ig_spread = data.get("investment_grade_spread")
        hy_spread = data.get("high_yield_spread")
        credit_spread = data.get("credit_spread")  # Generic credit spread

        normal_ig = self.parameters["normal_ig_spread"]
        normal_hy = self.parameters["normal_hy_spread"]
        stress_mult = self.parameters["stress_multiplier"]

        # Analyze available spreads
        spread_analysis = {}
        overall_stress = False

        if ig_spread is not None:
            spread_analysis["investment_grade"] = {
                "spread": ig_spread,
                "vs_normal": ig_spread / normal_ig,
                "stressed": ig_spread > normal_ig * stress_mult,
            }
            if ig_spread > normal_ig * stress_mult:
                overall_stress = True

        if hy_spread is not None:
            spread_analysis["high_yield"] = {
                "spread": hy_spread,
                "vs_normal": hy_spread / normal_hy,
                "stressed": hy_spread > normal_hy * stress_mult,
            }
            if hy_spread > normal_hy * stress_mult:
                overall_stress = True

        if credit_spread is not None:
            # Use IG normal as baseline for generic spread
            spread_analysis["credit"] = {
                "spread": credit_spread,
                "vs_normal": credit_spread / normal_ig,
                "stressed": credit_spread > normal_ig * stress_mult,
            }
            if credit_spread > normal_ig * stress_mult:
                overall_stress = True

        # Overall interpretation
        if overall_stress:
            interpretation = "Elevated credit spreads - financial stress conditions"
            impact_direction = "negative"
            confidence = 0.8
        elif any(analysis["vs_normal"] > 1.5 for analysis in spread_analysis.values()):
            interpretation = "Widening credit spreads - increasing risk aversion"
            impact_direction = "negative"
            confidence = 0.7
        elif all(analysis["vs_normal"] < 0.8 for analysis in spread_analysis.values()):
            interpretation = "Tight credit spreads - low risk environment"
            impact_direction = "positive"
            confidence = 0.7
        else:
            interpretation = "Normal credit spreads - balanced risk conditions"
            impact_direction = "neutral"
            confidence = 0.6

        # Asset class implications
        if overall_stress:
            asset_implications = {
                "equities": "negative - financial stress, higher discount rates",
                "bonds": "mixed - credit negative, treasuries positive",
                "credit": "negative - spread widening risk",
                "currencies": "mixed - flight to quality dynamics",
            }
        elif all(analysis["vs_normal"] < 0.9 for analysis in spread_analysis.values()):
            asset_implications = {
                "equities": "positive - low financial stress",
                "bonds": "negative - spread tightening limits upside",
                "credit": "positive - tight spreads, low default risk",
                "currencies": "positive - risk-on environment",
            }
        else:
            asset_implications = {
                "equities": "neutral - balanced credit conditions",
                "bonds": "neutral - normal spread environment",
                "credit": "neutral - fair value spreads",
            }

        return MacroeconomicResult(
            indicator_name=self.name,
            value=spread_analysis,
            interpretation=interpretation,
            impact_direction=impact_direction,
            confidence_level=confidence,
            business_cycle_impact="Credit spreads reflect current financial conditions and risk appetite",
            asset_class_implications=asset_implications,
            data_source=data.get("data_source", "user_provided"),
            metadata={
                "stress_detected": overall_stress,
                "normal_spreads": {"IG": normal_ig, "HY": normal_hy},
                "parameters": self.parameters,
            },
        )
