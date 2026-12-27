"""Phase adapter: translate macro signals into a ``CyclePosition``.

``PhaseAdapter`` takes a :class:`~macropy.analysis.suggestion.suggestion_result.CycleSignalSet`
and returns a :class:`~macropy.analysis.suggestion.suggestion_result.CyclePosition`
by applying the Economic Clock methodology:

Economic Clock quadrants
------------------------
  RECOVERY    | EXPANSION
  ─────────────────────────
  CONTRACTION | SLOWDOWN

The four-quadrant assignment is based on two dimensions:

1. **Growth trajectory** — z-scored real GDP growth relative to the
   country's own history (GDP z-score), with sign of HP-cycle component
   as a corroborating signal.
2. **Inflation trajectory** — z-scored CPI inflation relative to own history.

  ┌─────────────┬─────────────────────────────────────────┐
  │ Quadrant    │ Conditions                              │
  ├─────────────┼─────────────────────────────────────────┤
  │ EXPANSION   │ growth_z > 0  AND  inflation_z > 0      │
  │ SLOWDOWN    │ growth_z ≤ 0  AND  inflation_z > 0      │
  │ CONTRACTION │ growth_z ≤ 0  AND  inflation_z ≤ 0      │
  │ RECOVERY    │ growth_z > 0  AND  inflation_z ≤ 0      │
  └─────────────┴─────────────────────────────────────────┘

Corroborating signals (raise confidence): yield curve slope, credit gap,
output gap, rate direction.

Rate environment classification is derived from the ``RATE_DIRECTION``
column (computed by ``DerivedIndicators.add_yield_signals()``).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from macropy.analysis.suggestion.suggestion_result import (
    CyclePosition,
    CycleSignalSet,
    EconomicPhase,
    RateEnvironment,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Coverage-tier confidence caps
# ---------------------------------------------------------------------------

# Tier 1 — full OECD DF_FINMARK coverage (G10 + major OECD members): no cap.
# Tier 2 — partial OECD / BIS-only data: confidence capped at 0.75.
# Tier 3 — IMF + limited BIS/OECD only: confidence capped at 0.50.
_TIER_CONFIDENCE_CAP: Dict[int, float] = {1: 1.0, 2: 0.75, 3: 0.50}

# ---------------------------------------------------------------------------
# Confidence scoring helpers
# ---------------------------------------------------------------------------


def _bool_to_score(val: Optional[bool]) -> float:
    """Convert Optional bool to 0 / 0.5 / 1 confidence increment."""
    if val is None:
        return 0.0
    return 1.0 if val else 0.0


def _yc_confirms(slope: Optional[float], phase: str) -> Optional[bool]:
    """Does the yield curve slope directionally confirm the phase?"""
    if slope is None:
        return None
    # Normal (positive) slope → credit-friendly → expansion/recovery
    # Inverted (negative) slope → contraction / slowdown
    if phase in (EconomicPhase.EXPANSION, EconomicPhase.RECOVERY):
        return slope > 0
    return slope <= 0


def _credit_confirms(credit_gap: Optional[float], phase: str) -> Optional[bool]:
    """Does the credit gap align with the phase?"""
    if credit_gap is None:
        return None
    if phase in (EconomicPhase.EXPANSION, EconomicPhase.RECOVERY):
        return credit_gap >= 0
    return credit_gap < 0


def _output_gap_confirms(output_gap: Optional[float], phase: str) -> Optional[bool]:
    """Does the output gap align with above/below-trend classification?"""
    if output_gap is None:
        return None
    if phase in (EconomicPhase.EXPANSION, EconomicPhase.SLOWDOWN):
        return output_gap >= 0
    return output_gap < 0


def _rate_direction_confirms(rate_dir: Optional[str], phase: str) -> Optional[bool]:
    """Does the direction of rates align with the phase narrative?"""
    if rate_dir is None:
        return None
    # Late expansion / slowdown: often tightening
    if phase == EconomicPhase.SLOWDOWN:
        return rate_dir == RateEnvironment.TIGHTENING
    # Contraction / recovery: often easing
    if phase in (EconomicPhase.CONTRACTION, EconomicPhase.RECOVERY):
        return rate_dir == RateEnvironment.EASING
    # Expansion: either direction, no strong prior
    return None


# ---------------------------------------------------------------------------
# Phase adapter
# ---------------------------------------------------------------------------


class PhaseAdapter:
    """Translate a ``CycleSignalSet`` into a ``CyclePosition``.

    Parameters
    ----------
    growth_z_threshold:
        Absolute z-score threshold below which the growth signal is treated
        as ambiguous and confidence is penalised.  Default 0.3.
    inflation_z_threshold:
        Same for the inflation z-score.  Default 0.3.
    """

    def __init__(
        self,
        growth_z_threshold: float = 0.3,
        inflation_z_threshold: float = 0.3,
    ) -> None:
        self._g_thresh = growth_z_threshold
        self._i_thresh = inflation_z_threshold

    def adapt(self, signals: CycleSignalSet) -> CyclePosition:
        """Return a ``CyclePosition`` derived from *signals*.

        Parameters
        ----------
        signals:
            ``CycleSignalSet`` for one (country, year) observation.

        Returns
        -------
        CyclePosition
        """
        growth_z = signals.gdp_growth_z
        inflation_z = signals.inflation_z

        # ------------------------------------------------------------------
        # Step 1: Determine the quadrant using growth_z and inflation_z.
        # ------------------------------------------------------------------
        if growth_z is not None and inflation_z is not None:
            growth_up = growth_z > 0
            inflation_up = inflation_z > 0

            if growth_up and inflation_up:
                phase = EconomicPhase.EXPANSION
            elif not growth_up and inflation_up:
                phase = EconomicPhase.SLOWDOWN
            elif not growth_up and not inflation_up:
                phase = EconomicPhase.CONTRACTION
            else:  # growth_up and not inflation_up
                phase = EconomicPhase.RECOVERY

        elif signals.gdp_growth is not None:
            # Fall back to level: positive growth = expansion/recovery
            if signals.gdp_growth > 0:
                if signals.inflation is not None and signals.inflation > 2.0:
                    phase = EconomicPhase.EXPANSION
                else:
                    phase = EconomicPhase.RECOVERY
            else:
                phase = EconomicPhase.CONTRACTION
        else:
            # No data — default
            phase = EconomicPhase.EXPANSION
            growth_z = 0.0
            inflation_z = 0.0

        # ------------------------------------------------------------------
        # Step 2: Confidence score [0, 1]
        # ------------------------------------------------------------------
        confidence = 0.4  # base (we at least have phase assignment)

        # Penalty for ambiguous z-scores (near zero)
        if growth_z is not None and abs(growth_z) < self._g_thresh:
            confidence -= 0.1
        if inflation_z is not None and abs(inflation_z) < self._i_thresh:
            confidence -= 0.1

        # HP-cycle corroboration
        hp_cycle = signals.gdp_growth_hp_cycle
        if hp_cycle is not None:
            above_trend = hp_cycle > 0
            if phase in (EconomicPhase.EXPANSION, EconomicPhase.SLOWDOWN):
                confidence += 0.1 if above_trend else 0.0
            else:
                confidence += 0.1 if not above_trend else 0.0

        # Corroborating signals from other indicators
        corr_signals = [
            _yc_confirms(signals.yield_curve_slope, phase),
            _credit_confirms(signals.credit_gap, phase),
            _output_gap_confirms(signals.output_gap, phase),
            _rate_direction_confirms(signals.rate_direction, phase),
        ]
        n_available = sum(1 for x in corr_signals if x is not None)
        n_confirming = sum(1 for x in corr_signals if x is True)
        if n_available > 0:
            confirmation_rate = n_confirming / n_available
            confidence += 0.4 * confirmation_rate  # up to +0.4 from corr

        confidence = max(0.0, min(1.0, confidence))

        # Apply coverage-tier cap: countries with limited OECD/BIS data
        # cannot reliably achieve high confidence regardless of signal agreement.
        tier_cap = _TIER_CONFIDENCE_CAP.get(signals.coverage_tier, 0.50)
        confidence = min(confidence, tier_cap)

        # ------------------------------------------------------------------
        # Step 3: Rate environment
        # ------------------------------------------------------------------
        rate_env = self._classify_rate_environment(signals)

        logger.debug(
            "PhaseAdapter.adapt: %s %d → phase=%s, rate=%s, conf=%.2f",
            signals.ref_area,
            signals.time_period,
            phase,
            rate_env,
            confidence,
        )

        return CyclePosition(
            economic_phase=phase,
            financial_phase=signals.financial_phase or "expansion",
            rate_environment=rate_env,
            confidence=round(confidence, 3),
            growth_zscore=growth_z or 0.0,
            inflation_zscore=inflation_z or 0.0,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_rate_environment(signals: CycleSignalSet) -> str:
        """Map RATE_DIRECTION column → RateEnvironment constant."""
        rd = signals.rate_direction
        if rd == "tightening":
            return RateEnvironment.TIGHTENING
        if rd == "easing":
            return RateEnvironment.EASING
        return RateEnvironment.NEUTRAL
