"""
Macroeconomic Analysis Base Classes for MacroPy.

This module provides the foundation for macroeconomic analysis within the
MacroPy economic analysis toolkit, enabling top-down investment analysis.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


class BusinessCyclePhase(Enum):
    """Business cycle phases for economic analysis."""

    EXPANSION = "expansion"
    PEAK = "peak"
    CONTRACTION = "contraction"
    TROUGH = "trough"
    RECOVERY = "recovery"


class EconomicIndicatorType(Enum):
    """Types of economic indicators."""

    LEADING = "leading"  # Predict future economic activity
    LAGGING = "lagging"  # Confirm trends after they occur
    COINCIDENT = "coincident"  # Move with current economic activity


class MonetaryPolicyStance(Enum):
    """Central bank monetary policy stance."""

    ACCOMMODATIVE = "accommodative"  # Low rates, expansionary
    NEUTRAL = "neutral"  # Balanced policy
    RESTRICTIVE = "restrictive"  # High rates, contractionary
    UNKNOWN = "unknown"


@dataclass
class MacroeconomicResult:
    """
    Result container for macroeconomic analysis.

    Standardized format for all macroeconomic indicators and analyses.
    """

    indicator_name: str
    value: Union[float, Dict[str, Any]]
    interpretation: str
    impact_direction: str  # 'positive', 'negative', 'neutral'
    confidence_level: float  # 0-1 scale
    business_cycle_impact: Optional[str] = None
    asset_class_implications: Optional[Dict[str, str]] = None
    timestamp: Optional[datetime] = None
    data_source: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.metadata is None:
            self.metadata = {}


class BaseEconomicIndicator(ABC):
    """
    Abstract base class for economic indicators.

    All economic indicators should inherit from this class to ensure
    consistent interface and integration with the macroeconomic framework.
    """

    def __init__(
        self, name: str, description: str, indicator_type: EconomicIndicatorType
    ):
        self.name = name
        self.description = description
        self.indicator_type = indicator_type
        self.parameters = {}

    @abstractmethod
    def validate_data(self, data: Dict[str, Any]) -> bool:
        """Validate input data for the economic indicator."""

    @abstractmethod
    def calculate(self, data: Dict[str, Any]) -> MacroeconomicResult:
        """Calculate the economic indicator value and interpretation."""

    def set_parameters(self, **kwargs):
        """Set calculation parameters for the indicator."""
        self.parameters.update(kwargs)

    def get_required_fields(self) -> List[str]:
        """Return list of required data fields."""
        return []


class BaseMacroeconomicAnalysis(ABC):
    """
    Abstract base class for macroeconomic analysis modules.

    Provides framework for comprehensive macroeconomic assessment
    including business cycle analysis and policy impact evaluation.
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.indicators = {}
        self.analysis_parameters = {}

    @abstractmethod
    def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comprehensive macroeconomic analysis."""

    def add_indicator(self, indicator: BaseEconomicIndicator):
        """Add an economic indicator to the analysis framework."""
        self.indicators[indicator.name] = indicator

    def set_analysis_parameters(self, **kwargs):
        """Set parameters for the macroeconomic analysis."""
        self.analysis_parameters.update(kwargs)


def validate_economic_time_series(
    data: Dict[str, Any], field_name: str, min_periods: int = 1
) -> bool:
    """
    Validate economic time series data.

    Args:
        data: Input data dictionary
        field_name: Name of the field containing time series data
        min_periods: Minimum number of data points required

    Returns:
        bool: True if data is valid, False otherwise
    """
    if field_name not in data:
        return False

    time_series = data[field_name]

    if not isinstance(time_series, (pd.Series, pd.DataFrame, list, np.ndarray)):
        return False

    # Convert to pandas for length checking
    if isinstance(time_series, (list, np.ndarray)):
        time_series = pd.Series(time_series)

    if len(time_series) < min_periods:
        return False

    # Check for excessive missing values
    if isinstance(time_series, (pd.Series, pd.DataFrame)):
        missing_ratio = time_series.isnull().sum() / len(time_series)
        if isinstance(missing_ratio, pd.Series):
            missing_ratio = missing_ratio.max()
        if missing_ratio > 0.5:  # More than 50% missing
            return False

    return True


def validate_economic_value(
    data: Dict[str, Any],
    field_name: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> bool:
    """
    Validate single economic value.

    Args:
        data: Input data dictionary
        field_name: Name of the field containing the value
        min_value: Minimum allowed value (optional)
        max_value: Maximum allowed value (optional)

    Returns:
        bool: True if value is valid, False otherwise
    """
    if field_name not in data:
        return False

    value = data[field_name]

    if not isinstance(value, (int, float, np.number)):
        try:
            value = float(value)
        except (ValueError, TypeError):
            return False

    if np.isnan(value) or np.isinf(value):
        return False

    if min_value is not None and value < min_value:
        return False

    if max_value is not None and value > max_value:
        return False

    return True


def identify_business_cycle_phase(
    gdp_growth: float, unemployment_rate: float, inflation_rate: float, **kwargs
) -> BusinessCyclePhase:
    """
    Identify current business cycle phase based on key economic indicators.

    Args:
        gdp_growth: GDP growth rate (annualized %)
        unemployment_rate: Unemployment rate (%)
        inflation_rate: Inflation rate (%)
        **kwargs: Additional economic indicators

    Returns:
        BusinessCyclePhase: Current phase of business cycle
    """

    # Simple heuristic-based classification
    # In practice, this would use more sophisticated models

    if gdp_growth > 3.0 and unemployment_rate < 4.0:
        if inflation_rate > 3.0:
            return BusinessCyclePhase.PEAK
        else:
            return BusinessCyclePhase.EXPANSION

    elif gdp_growth < 0:
        if unemployment_rate > 7.0:
            return BusinessCyclePhase.TROUGH
        else:
            return BusinessCyclePhase.CONTRACTION

    elif gdp_growth > 0 and unemployment_rate > 6.0:
        return BusinessCyclePhase.RECOVERY

    else:
        # Default to expansion for moderate growth scenarios
        return BusinessCyclePhase.EXPANSION


def assess_monetary_policy_stance(
    federal_funds_rate: float,
    neutral_rate: float = 2.5,
    inflation_target: float = 2.0,
    current_inflation: Optional[float] = None,
) -> MonetaryPolicyStance:
    """
    Assess current monetary policy stance.

    Args:
        federal_funds_rate: Current federal funds rate
        neutral_rate: Estimated neutral interest rate
        inflation_target: Central bank inflation target
        current_inflation: Current inflation rate (optional)

    Returns:
        MonetaryPolicyStance: Current policy stance assessment
    """

    # Compare to neutral rate
    rate_differential = federal_funds_rate - neutral_rate

    if current_inflation is not None:
        # Adjust based on inflation dynamics
        inflation_differential = current_inflation - inflation_target

        if rate_differential < -0.5 or (
            rate_differential < 0 and inflation_differential < -0.5
        ):
            return MonetaryPolicyStance.ACCOMMODATIVE
        elif rate_differential > 0.5 or (
            rate_differential > 0 and inflation_differential > 0.5
        ):
            return MonetaryPolicyStance.RESTRICTIVE
        else:
            return MonetaryPolicyStance.NEUTRAL

    else:
        # Simple rate-based assessment
        if rate_differential < -0.5:
            return MonetaryPolicyStance.ACCOMMODATIVE
        elif rate_differential > 0.5:
            return MonetaryPolicyStance.RESTRICTIVE
        else:
            return MonetaryPolicyStance.NEUTRAL


def calculate_economic_surprise_index(
    actual_values: List[float],
    expected_values: List[float],
    weights: Optional[List[float]] = None,
) -> float:
    """
    Calculate economic surprise index comparing actual vs expected values.

    Args:
        actual_values: List of actual economic indicator values
        expected_values: List of expected/forecasted values
        weights: Optional weights for different indicators

    Returns:
        float: Economic surprise index (positive = better than expected)
    """

    if len(actual_values) != len(expected_values):
        raise ValueError("Actual and expected values must have same length")

    if weights is None:
        weights = [1.0] * len(actual_values)

    if len(weights) != len(actual_values):
        raise ValueError("Weights must have same length as values")

    surprises = []
    total_weight = 0

    for actual, expected, weight in zip(actual_values, expected_values, weights):
        if expected != 0:
            surprise = ((actual - expected) / abs(expected)) * weight
            surprises.append(surprise)
            total_weight += weight

    if total_weight == 0:
        return 0.0

    return sum(surprises) / total_weight * 100  # Return as percentage
