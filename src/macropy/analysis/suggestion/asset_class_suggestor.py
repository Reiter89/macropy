"""Asset-class allocation engine.

Translates a ``CyclePosition`` + ``CycleSignalSet`` into
``AssetClassAllocation`` tilt scores using the knowledge-base lookup maps.

Lookup fall-back hierarchy (3-tuple key):
  1. (econ_phase, fin_phase, rate_env)
  2. (econ_phase, fin_phase, "neutral")
  3. (econ_phase, "neutral", "neutral")
  4. ("neutral", "neutral", "neutral")  → all zeros

After the base lookup an optional yield-curve inversion overlay is applied:
if ``YIELD_CURVE_SLOPE < −0.5`` pp, long bonds receive an additional +0.5
and equities receive −0.5.
"""

from __future__ import annotations

import logging
from typing import Dict

from macropy.analysis.suggestion.knowledge_base.asset_class_cycle_map import (
    ASSET_CLASS_CYCLE_MAP,
)
from macropy.analysis.suggestion.suggestion_result import (
    AssetClassAllocation,
    CyclePosition,
    CycleSignalSet,
)

logger = logging.getLogger(__name__)

# Inversion overlay thresholds
_INVERSION_THRESHOLD: float = -0.5  # pp  (slope < this → inverted curve)
_INVERSION_BOND_BOOST: float = 0.5
_INVERSION_EQUITY_HIT: float = -0.5

_TILT_MIN: float = -2.0
_TILT_MAX: float = +2.0


def _cap(v: float) -> float:
    return max(_TILT_MIN, min(_TILT_MAX, v))


def _lookup(econ: str, fin: str, rate: str) -> Dict[str, float]:
    """Look up asset-class tilts with fall-back chain."""
    key = (econ, fin, rate)
    if key in ASSET_CLASS_CYCLE_MAP:
        return dict(ASSET_CLASS_CYCLE_MAP[key])

    key2 = (econ, fin, "neutral")
    if key2 in ASSET_CLASS_CYCLE_MAP:
        logger.debug("AssetClassSuggestor: fell back to key %s", key2)
        return dict(ASSET_CLASS_CYCLE_MAP[key2])

    key3 = (econ, "neutral", "neutral")
    if key3 in ASSET_CLASS_CYCLE_MAP:
        logger.debug("AssetClassSuggestor: fell back to key %s", key3)
        return dict(ASSET_CLASS_CYCLE_MAP[key3])

    logger.debug(
        "AssetClassSuggestor: using neutral fallback for (%s, %s, %s)", econ, fin, rate
    )
    return dict(ASSET_CLASS_CYCLE_MAP[("neutral", "neutral", "neutral")])


class AssetClassSuggestor:
    """Produce ``AssetClassAllocation`` from a cycle position and signals."""

    def suggest(
        self,
        position: CyclePosition,
        signals: CycleSignalSet,
    ) -> AssetClassAllocation:
        tilts = _lookup(
            position.economic_phase,
            position.financial_phase,
            position.rate_environment,
        )

        # Yield curve inversion overlay
        slope = signals.yield_curve_slope
        if slope is not None and slope < _INVERSION_THRESHOLD:
            tilts["gov_bonds_long"] = (
                tilts.get("gov_bonds_long", 0.0) + _INVERSION_BOND_BOOST
            )
            tilts["equities_broad"] = (
                tilts.get("equities_broad", 0.0) + _INVERSION_EQUITY_HIT
            )
            logger.debug(
                "AssetClassSuggestor: inversion overlay applied (slope=%.2f).", slope
            )

        # Confidence scaling: if confidence is low, tilt scores move toward 0
        scale = _confidence_scale(position.confidence)
        tilts = {k: _cap(v * scale) for k, v in tilts.items()}

        return AssetClassAllocation(
            gov_bonds_long=tilts.get("gov_bonds_long", 0.0),
            gov_bonds_short=tilts.get("gov_bonds_short", 0.0),
            equities_broad=tilts.get("equities_broad", 0.0),
            commodities=tilts.get("commodities", 0.0),
            real_estate=tilts.get("real_estate", 0.0),
            cash=tilts.get("cash", 0.0),
            fx_usd=tilts.get("fx_usd", 0.0),
        )


def _confidence_scale(confidence: float) -> float:
    """Map confidence [0, 1] to a scale factor [0.25, 1.0].

    Even low-confidence signals produce a small tilt (min 25%) rather than
    zeroing out completely.
    """
    return 0.25 + 0.75 * confidence
