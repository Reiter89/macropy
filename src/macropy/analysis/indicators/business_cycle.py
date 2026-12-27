"""
Business Cycle Analysis Framework.

This module provides comprehensive business cycle analysis capabilities,
including phase identification, leading indicators, and asset allocation implications.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from macropy.analysis.indicators.base import (
    BaseMacroeconomicAnalysis,
    BusinessCyclePhase,
    MacroeconomicResult,
    identify_business_cycle_phase,
    validate_economic_value,
)
from macropy.analysis.indicators.indicators import (
    CPIInflationIndicator,
    FederalFundsRateIndicator,
    GDPGrowthIndicator,
    UnemploymentIndicator,
    YieldCurveIndicator,
)


@dataclass
class BusinessCycleAssessment:
    """
    Comprehensive business cycle assessment result.
    """

    current_phase: BusinessCyclePhase
    phase_duration: Optional[int] = None  # Months in current phase
    phase_confidence: float = 0.0  # 0-1 confidence score
    next_phase_probability: Optional[Dict[BusinessCyclePhase, float]] = None
    leading_indicators_signal: str = "neutral"  # positive, negative, neutral
    turning_point_risk: float = 0.0  # 0-1 probability of phase change
    asset_allocation_recommendation: Optional[Dict[str, str]] = None
    recession_probability: float = 0.0  # 0-1 probability

    def __post_init__(self):
        if self.next_phase_probability is None:
            self.next_phase_probability = {}
        if self.asset_allocation_recommendation is None:
            self.asset_allocation_recommendation = {}


class BusinessCycleAnalyzer(BaseMacroeconomicAnalysis):
    """
    Business Cycle Analysis Framework.

    Analyzes current business cycle phase and provides forward-looking
    assessment based on economic indicators and historical patterns.
    """

    def __init__(self):
        super().__init__(
            name="Business Cycle Analyzer",
            description="Comprehensive business cycle phase identification and analysis",
        )

        # Initialize economic indicators
        self.add_indicator(GDPGrowthIndicator())
        self.add_indicator(UnemploymentIndicator())
        self.add_indicator(CPIInflationIndicator())
        self.add_indicator(YieldCurveIndicator())
        self.add_indicator(FederalFundsRateIndicator())

        # Set analysis parameters
        self.set_analysis_parameters(
            recession_threshold_gdp=-2.0,  # GDP contraction threshold
            expansion_threshold_gdp=2.0,  # GDP expansion threshold
            unemployment_threshold=6.0,  # High unemployment threshold
            yield_curve_inversion_threshold=-0.25,  # Yield curve inversion
            leading_indicator_weight=0.4,  # Weight for leading indicators
            coincident_indicator_weight=0.4,  # Weight for coincident indicators
            lagging_indicator_weight=0.2,  # Weight for lagging indicators
        )

    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate business cycle analysis data."""
        required_fields = ["gdp_growth", "unemployment_rate"]
        return all(validate_economic_value(data, field) for field in required_fields)

    def analyze(self, data: Dict[str, Any]) -> BusinessCycleAssessment:
        """
        Perform comprehensive business cycle analysis.

        Args:
            data: Dictionary containing economic indicators

        Returns:
            BusinessCycleAssessment: Complete business cycle assessment
        """
        if not self.validate_data(data):
            raise ValueError("Insufficient data for business cycle analysis")

        # Extract key indicators
        gdp_growth = data["gdp_growth"]
        unemployment_rate = data["unemployment_rate"]
        inflation_rate = data.get("inflation_rate", data.get("cpi_inflation", 2.0))

        # Identify current phase using primary method
        current_phase = identify_business_cycle_phase(
            gdp_growth, unemployment_rate, inflation_rate
        )

        # Calculate phase confidence based on indicator strength
        phase_confidence = self._calculate_phase_confidence(data, current_phase)

        # Assess leading indicators
        leading_signal = self._assess_leading_indicators(data)

        # Calculate recession probability
        recession_prob = self._calculate_recession_probability(data)

        # Estimate turning point risk
        turning_point_risk = self._assess_turning_point_risk(data, current_phase)

        # Generate next phase probabilities
        next_phase_probs = self._calculate_phase_transition_probabilities(
            current_phase, data, leading_signal
        )

        # Asset allocation recommendations
        asset_allocation = self._generate_asset_allocation_recommendations(
            current_phase, leading_signal, recession_prob
        )

        return BusinessCycleAssessment(
            current_phase=current_phase,
            phase_confidence=phase_confidence,
            next_phase_probability=next_phase_probs,
            leading_indicators_signal=leading_signal,
            turning_point_risk=turning_point_risk,
            asset_allocation_recommendation=asset_allocation,
            recession_probability=recession_prob,
        )

    def _calculate_phase_confidence(
        self, data: Dict[str, Any], phase: BusinessCyclePhase
    ) -> float:
        """Calculate confidence in current phase assessment."""

        gdp_growth = data["gdp_growth"]
        unemployment_rate = data["unemployment_rate"]

        confidence_factors = []

        # GDP confidence
        if phase in [BusinessCyclePhase.EXPANSION, BusinessCyclePhase.PEAK]:
            if gdp_growth > 2.0:
                confidence_factors.append(0.8)
            elif gdp_growth > 0:
                confidence_factors.append(0.5)
            else:
                confidence_factors.append(0.2)
        else:  # CONTRACTION, TROUGH, RECOVERY
            if gdp_growth < 0:
                confidence_factors.append(0.8)
            elif gdp_growth < 1.0:
                confidence_factors.append(0.6)
            else:
                confidence_factors.append(0.3)

        # Unemployment confidence
        if unemployment_rate < 4.0:
            if phase in [BusinessCyclePhase.EXPANSION, BusinessCyclePhase.PEAK]:
                confidence_factors.append(0.8)
            else:
                confidence_factors.append(0.4)
        elif unemployment_rate > 7.0:
            if phase in [BusinessCyclePhase.CONTRACTION, BusinessCyclePhase.TROUGH]:
                confidence_factors.append(0.8)
            else:
                confidence_factors.append(0.3)
        else:
            confidence_factors.append(0.6)  # Moderate confidence

        return np.mean(confidence_factors)

    def _assess_leading_indicators(self, data: Dict[str, Any]) -> str:
        """Assess leading indicators for forward-looking signals."""

        signals = []

        # Yield curve signal
        if "yield_spread" in data:
            yield_spread = data["yield_spread"]
            if yield_spread < -0.25:
                signals.append("negative")  # Inversion signals recession
            elif yield_spread > 2.0:
                signals.append("positive")  # Steep curve signals growth
            else:
                signals.append("neutral")

        # Federal funds rate signal (relative to neutral)
        if "federal_funds_rate" in data:
            fed_funds = data["federal_funds_rate"]
            neutral_rate = 2.5  # Assumption
            if fed_funds > neutral_rate + 1.0:
                signals.append("negative")  # Restrictive policy
            elif fed_funds < neutral_rate - 0.5:
                signals.append("positive")  # Accommodative policy
            else:
                signals.append("neutral")

        # Credit spreads signal
        if "investment_grade_spread" in data:
            ig_spread = data["investment_grade_spread"]
            if ig_spread > 2.0:  # Wide spreads
                signals.append("negative")
            elif ig_spread < 0.75:  # Tight spreads
                signals.append("positive")
            else:
                signals.append("neutral")

        # Aggregate signal
        if not signals:
            return "neutral"

        positive_count = signals.count("positive")
        negative_count = signals.count("negative")

        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"

    def _calculate_recession_probability(self, data: Dict[str, Any]) -> float:
        """Calculate probability of recession based on indicators."""

        recession_indicators = []

        # GDP indicator
        gdp_growth = data["gdp_growth"]
        if gdp_growth < -1.0:
            recession_indicators.append(0.8)
        elif gdp_growth < 0:
            recession_indicators.append(0.6)
        elif gdp_growth < 1.0:
            recession_indicators.append(0.3)
        else:
            recession_indicators.append(0.1)

        # Unemployment indicator
        unemployment_rate = data["unemployment_rate"]
        if unemployment_rate > 8.0:
            recession_indicators.append(0.7)
        elif unemployment_rate > 6.0:
            recession_indicators.append(0.4)
        else:
            recession_indicators.append(0.2)

        # Yield curve indicator
        if "yield_spread" in data:
            yield_spread = data["yield_spread"]
            if yield_spread < -0.5:
                recession_indicators.append(0.9)
            elif yield_spread < 0:
                recession_indicators.append(0.7)
            elif yield_spread < 0.5:
                recession_indicators.append(0.4)
            else:
                recession_indicators.append(0.1)

        # Credit spreads indicator
        if "investment_grade_spread" in data:
            ig_spread = data["investment_grade_spread"]
            if ig_spread > 3.0:
                recession_indicators.append(0.8)
            elif ig_spread > 2.0:
                recession_indicators.append(0.5)
            else:
                recession_indicators.append(0.2)

        # Average probability with weights
        if not recession_indicators:
            return 0.5  # Default moderate probability

        return min(np.mean(recession_indicators), 1.0)

    def _assess_turning_point_risk(
        self, data: Dict[str, Any], current_phase: BusinessCyclePhase
    ) -> float:
        """Assess risk of business cycle turning point."""

        risk_factors = []

        # Phase-specific turning point risks
        if current_phase == BusinessCyclePhase.EXPANSION:
            # Look for peak signals
            inflation_rate = data.get("inflation_rate", data.get("cpi_inflation", 2.0))
            if inflation_rate > 4.0:
                risk_factors.append(0.7)  # High inflation risk

            fed_funds = data.get("federal_funds_rate", 0)
            if fed_funds > 5.0:
                risk_factors.append(0.6)  # Restrictive policy risk

        elif current_phase == BusinessCyclePhase.PEAK:
            # Peak is inherently unstable
            risk_factors.append(0.8)

        elif current_phase == BusinessCyclePhase.CONTRACTION:
            # Look for trough signals
            gdp_growth = data["gdp_growth"]
            if gdp_growth > -1.0:  # Moderating contraction
                risk_factors.append(0.6)

        elif current_phase == BusinessCyclePhase.TROUGH:
            # Trough typically transitions to recovery
            risk_factors.append(0.7)

        # Leading indicators signal
        leading_signal = self._assess_leading_indicators(data)
        if leading_signal == "negative" and current_phase in [
            BusinessCyclePhase.EXPANSION,
            BusinessCyclePhase.PEAK,
        ]:
            risk_factors.append(0.8)
        elif leading_signal == "positive" and current_phase in [
            BusinessCyclePhase.CONTRACTION,
            BusinessCyclePhase.TROUGH,
        ]:
            risk_factors.append(0.7)

        return np.mean(risk_factors) if risk_factors else 0.3

    def _calculate_phase_transition_probabilities(
        self,
        current_phase: BusinessCyclePhase,
        data: Dict[str, Any],
        leading_signal: str,
    ) -> Dict[BusinessCyclePhase, float]:
        """Calculate probabilities for next business cycle phase."""

        # Base transition probabilities (simplified model)
        base_transitions = {
            BusinessCyclePhase.EXPANSION: {
                BusinessCyclePhase.EXPANSION: 0.7,
                BusinessCyclePhase.PEAK: 0.2,
                BusinessCyclePhase.CONTRACTION: 0.1,
            },
            BusinessCyclePhase.PEAK: {
                BusinessCyclePhase.PEAK: 0.3,
                BusinessCyclePhase.CONTRACTION: 0.7,
            },
            BusinessCyclePhase.CONTRACTION: {
                BusinessCyclePhase.CONTRACTION: 0.6,
                BusinessCyclePhase.TROUGH: 0.3,
                BusinessCyclePhase.RECOVERY: 0.1,
            },
            BusinessCyclePhase.TROUGH: {
                BusinessCyclePhase.TROUGH: 0.4,
                BusinessCyclePhase.RECOVERY: 0.6,
            },
            BusinessCyclePhase.RECOVERY: {
                BusinessCyclePhase.RECOVERY: 0.5,
                BusinessCyclePhase.EXPANSION: 0.5,
            },
        }

        base_probs = base_transitions.get(current_phase, {})

        # Adjust based on leading indicators
        if leading_signal == "positive":
            # Increase probability of positive transitions
            for phase, prob in base_probs.items():
                if phase in [BusinessCyclePhase.EXPANSION, BusinessCyclePhase.RECOVERY]:
                    base_probs[phase] = min(prob * 1.3, 1.0)
                elif phase in [
                    BusinessCyclePhase.CONTRACTION,
                    BusinessCyclePhase.TROUGH,
                ]:
                    base_probs[phase] = max(prob * 0.7, 0.0)

        elif leading_signal == "negative":
            # Increase probability of negative transitions
            for phase, prob in base_probs.items():
                if phase in [BusinessCyclePhase.CONTRACTION, BusinessCyclePhase.PEAK]:
                    base_probs[phase] = min(prob * 1.3, 1.0)
                elif phase in [
                    BusinessCyclePhase.EXPANSION,
                    BusinessCyclePhase.RECOVERY,
                ]:
                    base_probs[phase] = max(prob * 0.7, 0.0)

        # Normalize probabilities
        total_prob = sum(base_probs.values())
        if total_prob > 0:
            base_probs = {
                phase: prob / total_prob for phase, prob in base_probs.items()
            }

        return base_probs

    def _generate_asset_allocation_recommendations(
        self, phase: BusinessCyclePhase, leading_signal: str, recession_prob: float
    ) -> Dict[str, str]:
        """Generate asset allocation recommendations based on cycle analysis."""

        recommendations = {}

        if phase == BusinessCyclePhase.EXPANSION:
            if leading_signal == "positive":
                recommendations = {
                    "equities": "overweight - cyclical sectors favored",
                    "bonds": "underweight - rising rate environment",
                    "commodities": "overweight - demand growth",
                    "real_estate": "overweight - economic growth",
                    "cash": "underweight - opportunity cost high",
                }
            else:
                recommendations = {
                    "equities": "neutral - monitor for peak signals",
                    "bonds": "neutral - balanced positioning",
                    "commodities": "neutral - mixed demand signals",
                    "cash": "neutral - maintain flexibility",
                }

        elif phase == BusinessCyclePhase.PEAK:
            recommendations = {
                "equities": "underweight - high valuation risk",
                "bonds": "neutral - prepare for cycle turn",
                "commodities": "neutral - peak demand concerns",
                "cash": "overweight - preserve capital",
                "defensive_sectors": "overweight - utilities, healthcare",
            }

        elif phase == BusinessCyclePhase.CONTRACTION:
            recommendations = {
                "equities": "underweight - earnings downgrades",
                "bonds": "overweight - flight to quality",
                "commodities": "underweight - demand destruction",
                "cash": "overweight - capital preservation",
                "gold": "overweight - safe haven demand",
            }

        elif phase == BusinessCyclePhase.TROUGH:
            if leading_signal == "positive":
                recommendations = {
                    "equities": "overweight - attractive valuations",
                    "bonds": "neutral - rate cycle bottom",
                    "commodities": "neutral - demand recovery ahead",
                    "cash": "underweight - deploy capital",
                }
            else:
                recommendations = {
                    "equities": "neutral - wait for clearer signals",
                    "bonds": "overweight - continue defensive stance",
                    "cash": "overweight - maintain liquidity",
                }

        elif phase == BusinessCyclePhase.RECOVERY:
            recommendations = {
                "equities": "overweight - earnings recovery",
                "bonds": "underweight - rates likely rising",
                "commodities": "overweight - demand acceleration",
                "cyclical_sectors": "overweight - financials, industrials",
            }

        # Risk adjustments based on recession probability
        if recession_prob > 0.6:
            recommendations["risk_management"] = "defensive - high recession risk"
        elif recession_prob > 0.4:
            recommendations["risk_management"] = "cautious - elevated recession risk"
        else:
            recommendations["risk_management"] = "normal - low recession risk"

        return recommendations


def create_business_cycle_result(
    assessment: BusinessCycleAssessment,
) -> MacroeconomicResult:
    """
    Convert BusinessCycleAssessment to MacroeconomicResult format.

    Args:
        assessment: Business cycle assessment

    Returns:
        MacroeconomicResult: Formatted result
    """

    # Determine overall impact direction
    if assessment.recession_probability > 0.6:
        impact_direction = "negative"
    elif assessment.current_phase in [
        BusinessCyclePhase.EXPANSION,
        BusinessCyclePhase.RECOVERY,
    ]:
        impact_direction = "positive"
    else:
        impact_direction = "neutral"

    # Create interpretation
    interpretation = (
        f"Current phase: {assessment.current_phase.value.title()} "
        f"(confidence: {assessment.phase_confidence:.1%}). "
        f"Leading indicators: {assessment.leading_indicators_signal}. "
        f"Recession probability: {assessment.recession_probability:.1%}."
    )

    return MacroeconomicResult(
        indicator_name="Business Cycle Analysis",
        value={
            "current_phase": assessment.current_phase.value,
            "phase_confidence": assessment.phase_confidence,
            "recession_probability": assessment.recession_probability,
            "turning_point_risk": assessment.turning_point_risk,
            "leading_signal": assessment.leading_indicators_signal,
        },
        interpretation=interpretation,
        impact_direction=impact_direction,
        confidence_level=assessment.phase_confidence,
        business_cycle_impact=f"Currently in {assessment.current_phase.value} phase",
        asset_class_implications=assessment.asset_allocation_recommendation,
        metadata={
            "next_phase_probabilities": {
                phase.value: prob
                for phase, prob in assessment.next_phase_probability.items()
            },
            "analysis_framework": "multi_indicator_business_cycle_model",
        },
    )
