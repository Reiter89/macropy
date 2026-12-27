"""Frequency-correct derived indicators for quarterly macro panels."""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

__all__ = ["QuarterlyDerivedIndicators", "QUARTERLY_DEFAULTS"]


QUARTERLY_DEFAULTS = {
    "periods_per_year": 4,
    "hp_lambda": 1600.0,
    "yoy_periods": 4,
    "short_rolling_window": 4,
}


class QuarterlyDerivedIndicators:
    """Add quarterly growth, inflation, and lag signals to a canonical panel."""

    def __init__(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError("QuarterlyDerivedIndicators expects a two-level panel.")
        periods = panel.index.get_level_values("TIME_PERIOD")
        if not isinstance(periods, pd.PeriodIndex) or not periods.freqstr.startswith(
            "Q"
        ):
            raise ValueError(
                "QuarterlyDerivedIndicators requires quarterly PeriodIndex values."
            )
        self._panel = panel.sort_index().copy()

    def add_standard_signals(
        self,
        *,
        gdp_concept: str = "NGDP_R",
        price_concept: str = "PCPI",
        lag_concepts: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """Return the panel with standard quarterly transformations added."""
        result = self._panel.copy()
        # Real GDP is the analytical default. Keep nominal GDP growth too when
        # available because it remains useful for nominal-income analysis.
        growth_concepts = [gdp_concept]
        if gdp_concept != "NGDP" and "NGDP" in result:
            growth_concepts.append("NGDP")
        for concept in growth_concepts:
            if concept in result:
                result[f"{concept}_QOQ_PCH"] = self._pct_change(result[concept], 1)
                result[f"{concept}_YOY_PCH"] = self._pct_change(result[concept], 4)
        if price_concept in result:
            result[f"{price_concept}_QOQ_PCH"] = self._pct_change(
                result[price_concept], 1
            )
            result[f"{price_concept}_YOY_PCH"] = self._pct_change(
                result[price_concept], 4
            )
        for concept in lag_concepts or ():
            if concept in result:
                result[f"{concept}_LAG1Q"] = result.groupby(level="REF_AREA")[
                    concept
                ].shift(1)
        result = self._add_external_conditions(result)
        result = self._add_financial_conditions(result)
        return self._add_equity_signals(result)

    def _add_external_conditions(self, result: pd.DataFrame) -> pd.DataFrame:
        """Add exchange-rate momentum and current-account/GDP signals."""
        if "REER_IX" in result:
            result["REER_YOY_PCH"] = self._pct_change(result["REER_IX"], 4)
        required = {"BCA_USD", "NGDP_NSA", "FX_XDC_USD"}
        if required.issubset(result.columns):
            denominator = result["NGDP_NSA"].where(result["NGDP_NSA"] != 0)
            result["BCA_NGDP_PCT"] = (
                result["BCA_USD"] * result["FX_XDC_USD"] / denominator * 100.0
            )
        if {"GG_DEBT_GROSS_XDC", "NGDP_NSA"}.issubset(result.columns):
            annual_gdp = result.groupby(level="REF_AREA")["NGDP_NSA"].transform(
                lambda series: series.rolling(4, min_periods=4).sum()
            )
            annual_gdp = annual_gdp.where(annual_gdp != 0)
            result["GG_DEBT_GROSS_NGDP_PCT"] = (
                result["GG_DEBT_GROSS_XDC"] / annual_gdp * 100.0
            )
        return result

    @staticmethod
    def _add_financial_conditions(result: pd.DataFrame) -> pd.DataFrame:
        """Add yield-curve and inflation-adjusted interest-rate signals."""
        inflation = "PCPI_YOY_PCH"
        long_rate = "GOV_BOND_YIELD_LT"
        short_rate = "MONEY_MARKET_RATE"
        policy_rate = "CB_POLICY_RATE"
        if long_rate in result:
            if policy_rate in result:
                result["YIELD_CURVE_SLOPE"] = result[long_rate] - result[policy_rate]
            elif short_rate in result:
                result["YIELD_CURVE_SLOPE"] = result[long_rate] - result[short_rate]
            if inflation in result:
                result["REAL_YIELD_LT"] = result[long_rate] - result[inflation]
        if short_rate in result and inflation in result:
            result["REAL_SHORT_RATE"] = result[short_rate] - result[inflation]
        if policy_rate in result and inflation in result:
            result["REAL_POLICY_RATE"] = result[policy_rate] - result[inflation]
        return result

    @staticmethod
    def _add_equity_signals(result: pd.DataFrame) -> pd.DataFrame:
        """Derive stationary financial-condition features from share prices."""
        concept = "SHARE_PRICE_INDEX"
        if concept not in result:
            return result
        returns = QuarterlyDerivedIndicators._pct_change(result[concept], 1)
        result["EQUITY_RETURN_QOQ"] = returns
        peak = result.groupby(level="REF_AREA")[concept].transform(
            lambda series: series.rolling(4, min_periods=1).max()
        )
        result["EQUITY_DRAWDOWN_1Y"] = (result[concept] / peak - 1.0) * 100.0
        result["EQUITY_VOLATILITY_1Y"] = (
            returns.groupby(level="REF_AREA").transform(
                lambda series: series.rolling(4, min_periods=4).std()
            )
            * 2.0
        )
        return result

    @staticmethod
    def _pct_change(series: pd.Series, periods: int) -> pd.Series:
        return (
            series.groupby(level="REF_AREA").pct_change(
                periods=periods, fill_method=None
            )
            * 100.0
        )
