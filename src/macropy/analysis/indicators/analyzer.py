"""Standalone macro indicator orchestration over supplied economic data."""

from datetime import date, datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np

from macropy.analysis.indicators.base import MacroeconomicResult
from macropy.analysis.indicators.business_cycle import (
    BusinessCycleAnalyzer,
    create_business_cycle_result,
)
from macropy.analysis.indicators.indicators import (
    CoreInflationIndicator,
    CPIInflationIndicator,
    CreditSpreadsIndicator,
    FederalFundsRateIndicator,
    GDPGrowthIndicator,
    IndustrialProductionIndicator,
    PPIInflationIndicator,
    UnemploymentIndicator,
    YieldCurveIndicator,
)
from macropy.exceptions import ValidationError

from .registry import FunctionRegistry, safe_calculate, validate_fields


class MacroeconomicAnalyzer:
    """
    Comprehensive macroeconomic analyzer.

    Provides top-down macroeconomic analysis including:
    - Economic growth indicators (GDP, employment, industrial production)
    - Inflation measures (CPI, core, PPI)
    - Interest rate environment (Fed funds, yield curve, credit spreads)
    - Business cycle assessment
    - Monetary policy analysis
    - Asset class implications

    Automatically selects applicable economic indicators based on available data
    and provides comprehensive macroeconomic assessment.
    """

    def __init__(
        self,
        asset_data: Optional[Dict[str, Any]] = None,
        analysis_date: Optional[Union[str, date, datetime]] = None,
    ):
        """
        Initialize the macroeconomic analyzer.

        Args:
            asset_data: Dictionary containing economic data and parameters
            analysis_date: Date for analysis (optional)
        """
        self.asset_data = dict(asset_data or {})
        if analysis_date is None:
            self.analysis_date = date.today()
        elif isinstance(analysis_date, datetime):
            self.analysis_date = analysis_date.date()
        elif isinstance(analysis_date, date):
            self.analysis_date = analysis_date
        else:
            self.analysis_date = date.fromisoformat(analysis_date)

        # Initialize function registry for economic indicators
        self.registry = FunctionRegistry()
        self._register_all_methods()

        # Initialize economic indicators
        self.indicators = {
            "gdp_growth": GDPGrowthIndicator(),
            "unemployment": UnemploymentIndicator(),
            "industrial_production": IndustrialProductionIndicator(),
            "cpi_inflation": CPIInflationIndicator(),
            "core_inflation": CoreInflationIndicator(),
            "ppi_inflation": PPIInflationIndicator(),
            "federal_funds_rate": FederalFundsRateIndicator(),
            "yield_curve": YieldCurveIndicator(),
            "credit_spreads": CreditSpreadsIndicator(),
        }

        # Initialize business cycle analyzer
        self.business_cycle_analyzer = BusinessCycleAnalyzer()

    def get_asset_identifier(self) -> str:
        """Return economic region/country identifier."""
        return (
            self.asset_data.get("country")
            or self.asset_data.get("region")
            or self.asset_data.get("economy")
            or "Macroeconomic Analysis"
        )

    def get_asset_type(self) -> str:
        """Return asset type."""
        return "macroeconomic"

    def get_available_methods(self) -> List[str]:
        """Return list of available macroeconomic analysis methods."""
        return list(self.registry.get_registered_methods().keys())

    def analyze(self, method: str = "auto") -> Union[float, Dict[str, Any]]:
        """
        Calculate macroeconomic analysis result for specified method.

        Args:
            method: Specific economic indicator name or 'auto' for comprehensive analysis

        Returns:
            Macroeconomic analysis result or comprehensive analysis
        """
        if method == "auto":
            return self.process_all(self.asset_data)

        # Execute specific economic indicator
        applicable_specs = self.registry.find_applicable_functions(
            set(self.asset_data.keys())
        )
        if method in applicable_specs:
            spec = applicable_specs[method]
            return safe_calculate(spec.function, self.asset_data)
        else:
            return np.nan

    def _get_required_fields(self) -> List[str]:
        """Return minimal required fields for macroeconomic analysis."""
        return []  # Flexible - different analyses need different data

    def _validate_input_data(self, asset_data: Optional[Dict[str, Any]] = None) -> None:
        """Validate macroeconomic data."""
        if asset_data is None:
            asset_data = self.asset_data

        # Check if we have any economic data
        economic_fields = [
            "gdp_growth",
            "unemployment_rate",
            "inflation_rate",
            "cpi_inflation",
            "federal_funds_rate",
            "yield_spread",
            "industrial_production_growth",
        ]

        if not any(field in asset_data for field in economic_fields):
            raise ValidationError(
                "No economic data provided for macroeconomic analysis"
            )

    def _register_all_methods(self):
        """Register all macroeconomic analysis methods."""

        # Growth Indicators
        self.registry.register(
            name="gdp_growth_analysis",
            required_fields=["gdp_growth"],
            optional_fields=["gdp_data", "data_source", "frequency"],
            description="GDP growth rate analysis and economic implications",
            interpretation="Economic growth momentum and business cycle position",
            category="growth_indicators",
            function=self._calculate_gdp_growth_analysis,
            complexity="basic",
        )

        self.registry.register(
            name="unemployment_analysis",
            required_fields=["unemployment_rate"],
            optional_fields=["unemployment_data", "natural_rate"],
            description="Unemployment rate analysis and labor market conditions",
            interpretation="Labor market tightness and wage inflation pressure",
            category="growth_indicators",
            function=self._calculate_unemployment_analysis,
            complexity="basic",
        )

        self.registry.register(
            name="industrial_production_analysis",
            required_fields=["industrial_production_growth"],
            optional_fields=["industrial_production_data"],
            description="Industrial production growth analysis",
            interpretation="Manufacturing sector health and business investment",
            category="growth_indicators",
            function=self._calculate_industrial_production_analysis,
            complexity="basic",
        )

        # Inflation Indicators
        self.registry.register(
            name="cpi_inflation_analysis",
            required_fields=["cpi_inflation"],
            optional_fields=["cpi_data", "target_inflation"],
            description="Consumer price inflation analysis",
            interpretation="Consumer price pressures and purchasing power",
            category="inflation_indicators",
            function=self._calculate_cpi_inflation_analysis,
            complexity="basic",
        )

        self.registry.register(
            name="core_inflation_analysis",
            required_fields=["core_inflation"],
            optional_fields=["core_cpi_data", "target_inflation"],
            description="Core inflation analysis (excluding food and energy)",
            interpretation="Underlying inflation trends for monetary policy",
            category="inflation_indicators",
            function=self._calculate_core_inflation_analysis,
            complexity="basic",
        )

        self.registry.register(
            name="ppi_inflation_analysis",
            required_fields=["ppi_inflation"],
            optional_fields=["ppi_data"],
            description="Producer price inflation analysis",
            interpretation="Producer cost pressures and future CPI trends",
            category="inflation_indicators",
            function=self._calculate_ppi_inflation_analysis,
            complexity="basic",
        )

        # Interest Rate Indicators
        self.registry.register(
            name="federal_funds_analysis",
            required_fields=["federal_funds_rate"],
            optional_fields=["current_inflation", "neutral_rate", "inflation_target"],
            description="Federal funds rate and monetary policy analysis",
            interpretation="Monetary policy stance and financial conditions",
            category="monetary_policy",
            function=self._calculate_federal_funds_analysis,
            complexity="intermediate",
        )

        self.registry.register(
            name="yield_curve_analysis",
            required_fields=["yield_spread"],
            optional_fields=["yield_curve_data", "short_maturity", "long_maturity"],
            description="Yield curve shape analysis and recession signals",
            interpretation="Interest rate expectations and recession probability",
            category="monetary_policy",
            function=self._calculate_yield_curve_analysis,
            complexity="intermediate",
        )

        # At least one spread is required — make all three optional and guard in the function
        self.registry.register(
            name="credit_spreads_analysis",
            required_fields=[],
            optional_fields=[
                "investment_grade_spread",
                "high_yield_spread",
                "credit_spread",
                "normal_ig_spread",
                "normal_hy_spread",
            ],
            description="Corporate credit spreads analysis",
            interpretation="Credit risk conditions and financial stress",
            category="financial_conditions",
            function=self._calculate_credit_spreads_analysis,
            complexity="intermediate",
        )

        # Business Cycle Analysis
        self.registry.register(
            name="business_cycle_analysis",
            required_fields=["gdp_growth", "unemployment_rate"],
            optional_fields=[
                "inflation_rate",
                "yield_spread",
                "federal_funds_rate",
                "investment_grade_spread",
                "industrial_production_growth",
            ],
            description="Comprehensive business cycle phase analysis",
            interpretation="Current cycle phase and turning point assessment",
            category="business_cycle",
            function=self._calculate_business_cycle_analysis,
            complexity="advanced",
        )

    # Economic Indicator Calculation Methods
    def _safe_calculate_indicator(
        self, indicator_name: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Safely calculate an economic indicator with error handling."""
        try:
            indicator = self.indicators[indicator_name]
            result = indicator.calculate(data)

            if isinstance(result, MacroeconomicResult):
                return self._format_macroeconomic_result(result)
            else:
                return {
                    "indicator_name": indicator_name,
                    "value": np.nan,
                    "interpretation": "Calculation failed",
                    "impact_direction": "neutral",
                    "confidence_level": 0.0,
                    "timestamp": datetime.now(),
                    "metadata": {"error": "Invalid calculation result"},
                }
        except Exception as e:
            return {
                "indicator_name": indicator_name,
                "value": np.nan,
                "interpretation": f"Calculation error: {str(e)}",
                "impact_direction": "neutral",
                "confidence_level": 0.0,
                "timestamp": datetime.now(),
                "metadata": {"error": str(e)},
            }

    def _format_macroeconomic_result(
        self, result: MacroeconomicResult
    ) -> Dict[str, Any]:
        """Format macroeconomic results consistently with the analyzer API."""
        return {
            "indicator_name": result.indicator_name,
            "value": result.value,
            "interpretation": result.interpretation,
            "impact_direction": result.impact_direction,
            "confidence_level": result.confidence_level,
            "business_cycle_impact": result.business_cycle_impact,
            "asset_class_implications": result.asset_class_implications,
            "timestamp": result.timestamp,
            "data_source": result.data_source,
            "metadata": result.metadata,
        }

    def _calculate_gdp_growth_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate GDP growth analysis."""
        return self._safe_calculate_indicator("gdp_growth", data)

    def _calculate_unemployment_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate unemployment analysis."""
        return self._safe_calculate_indicator("unemployment", data)

    def _calculate_industrial_production_analysis(
        self, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate industrial production analysis."""
        return self._safe_calculate_indicator("industrial_production", data)

    def _calculate_cpi_inflation_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate CPI inflation analysis."""
        return self._safe_calculate_indicator("cpi_inflation", data)

    def _calculate_core_inflation_analysis(
        self, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate core inflation analysis."""
        return self._safe_calculate_indicator("core_inflation", data)

    def _calculate_ppi_inflation_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate PPI inflation analysis."""
        return self._safe_calculate_indicator("ppi_inflation", data)

    def _calculate_federal_funds_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate federal funds rate analysis."""
        return self._safe_calculate_indicator("federal_funds_rate", data)

    def _calculate_yield_curve_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate yield curve analysis."""
        return self._safe_calculate_indicator("yield_curve", data)

    def _calculate_credit_spreads_analysis(
        self, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate credit spreads analysis."""
        return self._safe_calculate_indicator("credit_spreads", data)

    def _calculate_business_cycle_analysis(
        self, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate business cycle analysis."""
        try:
            assessment = self.business_cycle_analyzer.analyze(data)
            result = create_business_cycle_result(assessment)
            return self._format_macroeconomic_result(result)
        except Exception as e:
            return {
                "indicator_name": "business_cycle_analysis",
                "value": np.nan,
                "interpretation": f"Business cycle analysis error: {str(e)}",
                "impact_direction": "neutral",
                "confidence_level": 0.0,
                "timestamp": datetime.now(),
                "metadata": {"error": str(e)},
            }

    def process_all(self, asset_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate ALL applicable macroeconomic indicators based on available data.

        Args:
            asset_data: Dictionary containing economic data and parameters

        Returns:
            Comprehensive macroeconomic analysis results
        """
        # Store asset data for calculation methods
        self.asset_data = asset_data

        # Analyze input data
        try:
            self._validate_input_data(asset_data)
        except ValidationError as e:
            return {
                "error": str(e),
                "applicable_methods": [],
                "calculated_metrics": {},
                "failed_calculations": {"validation": str(e)},
            }

        # Find applicable functions based on available data
        available_fields = set(asset_data.keys())
        applicable_functions = self.registry.find_applicable_functions(available_fields)

        # Execute all applicable functions
        calculated_metrics = {}
        failed_calculations = {}
        execution_log = []

        for func_name, func_spec in applicable_functions.items():
            try:
                # Validate required fields have valid values
                if validate_fields(asset_data, func_spec.required_fields):
                    result = safe_calculate(func_spec.function, asset_data)
                    calculated_metrics[func_name] = result
                    execution_log.append(f"? {func_name}: Successfully calculated")
                else:
                    failed_calculations[func_name] = (
                        "Required fields have invalid values"
                    )
                    execution_log.append(f"? {func_name}: Invalid field values")

            except Exception as e:
                failed_calculations[func_name] = str(e)
                execution_log.append(f"? {func_name}: {str(e)}")

        # Generate overall economic outlook
        economic_outlook = self._generate_economic_outlook(calculated_metrics)

        # Compile comprehensive results
        return {
            "economy_identifier": self.get_asset_identifier(),
            "analysis_date": (
                self.analysis_date.isoformat() if self.analysis_date else None
            ),
            "applicable_methods": list(applicable_functions.keys()),
            "calculated_metrics": calculated_metrics,
            "failed_calculations": failed_calculations,
            "execution_log": execution_log,
            "economic_outlook": economic_outlook,
            "summary_statistics": {
                "successful_calculations": len(calculated_metrics),
                "failed_calculations": len(failed_calculations),
                "data_fields_available": len(asset_data),
                "business_cycle_analyzed": "business_cycle_analysis"
                in calculated_metrics,
            },
        }

    def _generate_economic_outlook(
        self, calculated_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate overall economic outlook from calculated metrics."""

        positive_signals = 0
        negative_signals = 0
        total_confidence = 0.0
        signal_count = 0

        # Analyze impact directions and confidence levels
        for result in calculated_metrics.values():
            if isinstance(result, dict) and "impact_direction" in result:
                if result["impact_direction"] == "positive":
                    positive_signals += 1
                elif result["impact_direction"] == "negative":
                    negative_signals += 1

                if "confidence_level" in result:
                    total_confidence += result["confidence_level"]
                    signal_count += 1

        # Determine overall outlook
        if positive_signals > negative_signals:
            overall_outlook = "POSITIVE"
        elif negative_signals > positive_signals:
            overall_outlook = "NEGATIVE"
        else:
            overall_outlook = "NEUTRAL"

        average_confidence = (
            total_confidence / signal_count if signal_count > 0 else 0.0
        )

        # Extract business cycle information if available
        business_cycle_info = {}
        if "business_cycle_analysis" in calculated_metrics:
            bc_result = calculated_metrics["business_cycle_analysis"]
            if isinstance(bc_result, dict) and "value" in bc_result:
                business_cycle_info = bc_result["value"]

        return {
            "overall_outlook": overall_outlook,
            "confidence_level": average_confidence,
            "positive_signals": positive_signals,
            "negative_signals": negative_signals,
            "neutral_signals": len(calculated_metrics)
            - positive_signals
            - negative_signals,
            "business_cycle_info": business_cycle_info,
            "key_risks": self._identify_key_risks(calculated_metrics),
            "key_opportunities": self._identify_key_opportunities(calculated_metrics),
        }

    def _identify_key_risks(self, calculated_metrics: Dict[str, Any]) -> List[str]:
        """Identify key economic risks from calculated metrics."""
        risks = []

        for method_name, result in calculated_metrics.items():
            if (
                isinstance(result, dict)
                and result.get("impact_direction") == "negative"
            ):
                if result.get("confidence_level", 0) > 0.7:
                    risks.append(
                        f"{method_name}: {result.get('interpretation', 'High risk signal')}"
                    )

        return risks[:5]  # Return top 5 risks

    def _identify_key_opportunities(
        self, calculated_metrics: Dict[str, Any]
    ) -> List[str]:
        """Identify key economic opportunities from calculated metrics."""
        opportunities = []

        for method_name, result in calculated_metrics.items():
            if (
                isinstance(result, dict)
                and result.get("impact_direction") == "positive"
            ):
                if result.get("confidence_level", 0) > 0.7:
                    opportunities.append(
                        f"{method_name}: {result.get('interpretation', 'Positive signal')}"
                    )

        return opportunities[:5]  # Return top 5 opportunities
