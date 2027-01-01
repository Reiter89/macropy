"""Extract a ``CycleSignalSet`` from an enriched macro panel row.

The ``CycleSignalExtractor`` reads one (country, year) observation from the
AnnualFetcher enriched panel and maps the standardised column names to the
fields of :class:`~macropy.analysis.suggestion.suggestion_result.CycleSignalSet`.

Column mapping
--------------
The extractor is tolerant of missing columns: if a column is absent from the
panel, the corresponding signal field is set to ``None``.

Commodity trend classification
--------------------------------
Global commodity trends use IMF G001 (world) group data — if global commodity
price change columns are present they are used, otherwise the country-level
terms-of-trade change (``TTPCH_yoy``) serves as a proxy.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from macropy.analysis.suggestion.suggestion_result import CycleSignalSet
from macropy.config.data.fetchers.oecd.config_oecd_areas import get_coverage_tier

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# IMF column mapping — actual column names from the enriched panel
# ---------------------------------------------------------------------------

_COL_GDP_GROWTH = "NGDP_RPCH"  # real GDP growth %
_COL_GDP_GROWTH_Z = "NGDP_RPCH_z"  # z-score
_COL_GDP_HP_CYCLE = "NGDP_RPCH_hp_cycle"
_COL_INFLATION = "PCPIPCH"  # CPI inflation %
_COL_INFLATION_Z = "PCPIPCH_z"
_COL_UNEMPLOYMENT = "LUR"
_COL_OUTPUT_GAP = "NGAP"

# BIS / OECD columns
_COL_POLICY_RATE = "CB_POLICY_RATE"
_COL_RATE_DIR = "RATE_DIRECTION"
_COL_YC_SLOPE = "YIELD_CURVE_SLOPE"
_COL_REAL_YIELD_LT = "REAL_YIELD_LT"
_COL_REAL_SHORT = "REAL_SHORT_RATE"
_COL_CREDIT_GAP = "CREDIT_GAP"
_COL_DSR = "DEBT_SERVICE_RATIO"
_COL_FCI = "fci"
_COL_FCI_UNC = "fci_uncertainty"
_COL_REER_CYC = "REER_hp_cycle"
_COL_HOUSE_CYC = "HOUSE_PRICE_REAL_hp_cycle"
_COL_TT_Z = "TTPCH_z"  # terms of trade z-score

# Global commodity columns (IMF PCPS codes mapped by AnnualFetcher)
_COL_OIL_YOY = "POILAPSP_yoy"  # global oil price % yoy  (if present)
_COL_METALS_YOY = "PMETA_yoy"  # global metals price % yoy
_COL_FOOD_YOY = "PFOOD_yoy"  # global food price % yoy


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _get(row: pd.Series, col: str) -> Optional[float]:
    """Return float value or None if missing / NaN."""
    if col not in row.index:
        return None
    val = row[col]
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _get_str(row: pd.Series, col: str) -> Optional[str]:
    """Return string value or None if missing."""
    if col not in row.index:
        return None
    val = row[col]
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return str(val)


def _classify_trend(yoy: Optional[float], threshold: float = 5.0) -> Optional[str]:
    """Classify a yoy % change as 'rising', 'falling', or 'neutral'."""
    if yoy is None:
        return None
    if yoy > threshold:
        return "rising"
    if yoy < -threshold:
        return "falling"
    return "neutral"


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class CycleSignalExtractor:
    """Extract a ``CycleSignalSet`` from a single panel row.

    Parameters
    ----------
    commodity_threshold_pct:
        YoY % change threshold for classifying commodity trends as
        "rising" or "falling".  Default is 5 %.
    """

    def __init__(self, commodity_threshold_pct: float = 5.0) -> None:
        self._comm_thresh = commodity_threshold_pct

    def extract(
        self,
        row: pd.Series,
        ref_area: str,
        time_period: int,
        financial_phase: Optional[str] = None,
    ) -> CycleSignalSet:
        """Build a ``CycleSignalSet`` from a panel row.

        Parameters
        ----------
        row:
            A single row from the enriched panel (with MultiIndex already
            reset or selected).
        ref_area:
            ISO-2 country code.
        time_period:
            Year integer.
        financial_phase:
            Financial cycle phase string (computed externally from FCI /
            credit gap signals), or ``None`` to auto-classify.

        Returns
        -------
        CycleSignalSet
        """
        # commodity trends
        energy_trend = _classify_trend(_get(row, _COL_OIL_YOY), self._comm_thresh)
        metals_trend = _classify_trend(_get(row, _COL_METALS_YOY), self._comm_thresh)
        food_trend = _classify_trend(_get(row, _COL_FOOD_YOY), self._comm_thresh)

        # If global commodity cols absent, use country terms-of-trade as proxy
        if energy_trend is None and metals_trend is None and food_trend is None:
            tt_z = _get(row, _COL_TT_Z)
            if tt_z is not None:
                energy_trend = (
                    "rising" if tt_z > 1 else ("falling" if tt_z < -1 else "neutral")
                )
                metals_trend = energy_trend
                food_trend = energy_trend

        # Infer financial phase if not provided
        if financial_phase is None:
            financial_phase = self._infer_financial_phase(row)

        return CycleSignalSet(
            gdp_growth=_get(row, _COL_GDP_GROWTH),
            gdp_growth_z=_get(row, _COL_GDP_GROWTH_Z),
            gdp_growth_hp_cycle=_get(row, _COL_GDP_HP_CYCLE),
            inflation=_get(row, _COL_INFLATION),
            inflation_z=_get(row, _COL_INFLATION_Z),
            unemployment=_get(row, _COL_UNEMPLOYMENT),
            output_gap=_get(row, _COL_OUTPUT_GAP),
            policy_rate=_get(row, _COL_POLICY_RATE),
            rate_direction=_get_str(row, _COL_RATE_DIR),
            yield_curve_slope=_get(row, _COL_YC_SLOPE),
            real_yield_lt=_get(row, _COL_REAL_YIELD_LT),
            real_short_rate=_get(row, _COL_REAL_SHORT),
            credit_gap=_get(row, _COL_CREDIT_GAP),
            debt_service_ratio=_get(row, _COL_DSR),
            fci=_get(row, _COL_FCI),
            fci_uncertainty=_get(row, _COL_FCI_UNC),
            financial_phase=financial_phase,
            reer_hp_cycle=_get(row, _COL_REER_CYC),
            house_price_hp_cycle=_get(row, _COL_HOUSE_CYC),
            terms_of_trade_z=_get(row, _COL_TT_Z),
            energy_trend=energy_trend,
            metals_trend=metals_trend,
            food_trend=food_trend,
            coverage_tier=get_coverage_tier(ref_area),
            ref_area=ref_area,
            time_period=time_period,
        )

    def _infer_financial_phase(self, row: pd.Series) -> str:
        """Classify financial cycle phase from credit gap + FCI signals."""
        from macropy.analysis.suggestion.suggestion_result import FinancialCyclePhase

        credit_gap = _get(row, _COL_CREDIT_GAP)
        fci = _get(row, _COL_FCI)
        _get(row, _COL_DSR)

        # Simple rule-based classification:
        # Expansion: credit gap positive AND FCI loose (negative)
        # Peak:      credit gap positive AND FCI neutral-to-tight
        # Contraction: credit gap negative or falling rapidly
        # Trough:    credit gap negative AND FCI loosening (easing observed)
        if credit_gap is not None and fci is not None:
            if credit_gap > 2 and fci < 0:
                return FinancialCyclePhase.EXPANSION
            if credit_gap > 2 and fci >= 0:
                return FinancialCyclePhase.PEAK
            if credit_gap < -1:
                return (
                    FinancialCyclePhase.CONTRACTION
                    if fci > 0
                    else FinancialCyclePhase.TROUGH
                )
        if credit_gap is not None:
            if credit_gap > 2:
                return FinancialCyclePhase.EXPANSION
            if credit_gap < -1:
                return FinancialCyclePhase.CONTRACTION
        if fci is not None:
            if fci < -0.5:
                return FinancialCyclePhase.EXPANSION
            if fci > 0.5:
                return FinancialCyclePhase.CONTRACTION
        return FinancialCyclePhase.EXPANSION  # default
