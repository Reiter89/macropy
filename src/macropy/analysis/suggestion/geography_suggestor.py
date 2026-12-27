"""Geographic allocation engine.

Translates cycle position and USD signal into ``GeographicAllocation``
tilt scores using the ``GEOGRAPHY_CYCLE_MAP`` knowledge base.

USD trend classification
------------------------
Uses the REER HP-cycle signal: if the US REER cycle is above trend
(positive), the USD is classified as "strengthening"; if below trend,
"weakening".  Since this module operates per country, the USD trend
defaults to "neutral" for non-US countries unless a global signal is
supplied explicitly.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from macropy.analysis.suggestion.knowledge_base.geography_cycle_map import (
    GEOGRAPHY_CYCLE_MAP,
)
from macropy.analysis.suggestion.suggestion_result import (
    CyclePosition,
    CycleSignalSet,
    GeographicAllocation,
)

logger = logging.getLogger(__name__)

_TILT_MIN: float = -2.0
_TILT_MAX: float = +2.0


def _cap(v: float) -> float:
    return max(_TILT_MIN, min(_TILT_MAX, v))


def _confidence_scale(confidence: float) -> float:
    return 0.25 + 0.75 * confidence


def _classify_usd_trend(
    signals: CycleSignalSet, us_reer_cycle: Optional[float] = None
) -> str:
    """Return 'strengthening', 'weakening', or 'neutral'."""
    reer_val = us_reer_cycle if us_reer_cycle is not None else signals.reer_hp_cycle
    if reer_val is None:
        return "neutral"
    if reer_val > 1.5:
        return "strengthening"
    if reer_val < -1.5:
        return "weakening"
    return "neutral"


def _lookup(econ: str, rate: str, usd: str):
    """Look up geographic tilts with fall-back chain."""
    key = (econ, rate, usd)
    if key in GEOGRAPHY_CYCLE_MAP:
        return dict(GEOGRAPHY_CYCLE_MAP[key])

    key2 = (econ, rate, "neutral")
    if key2 in GEOGRAPHY_CYCLE_MAP:
        return dict(GEOGRAPHY_CYCLE_MAP[key2])

    key3 = (econ, "neutral", "neutral")
    if key3 in GEOGRAPHY_CYCLE_MAP:
        return dict(GEOGRAPHY_CYCLE_MAP[key3])

    return dict(GEOGRAPHY_CYCLE_MAP[("neutral", "neutral", "neutral")])


class GeographySuggestor:
    """Produce ``GeographicAllocation`` from cycle position and signals.

    Parameters
    ----------
    us_reer_cycle:
        Optional US REER HP-cycle value.  If the engine is called for a
        non-US country this allows passing the US-specific REER cycle rather
        than the country's own REER.  Pass ``None`` to use the country's own
        REER signal.
    sync_scores:
        Optional dict mapping region names (matching
        :class:`~macropy.analysis.suggestion.GeographicAllocation` fields)
        to ``P(expansion)`` ∈ [0, 1], as returned by
        :meth:`~macropy.analysis.CommonCycleModel.region_expansion_probs`.
        When provided, each region's tilt is nudged toward the forward-looking
        phase signal: ``P > 0.5`` boosts the tilt, ``P < 0.5`` reduces it.
    """

    def __init__(
        self,
        us_reer_cycle: Optional[float] = None,
        sync_scores: Optional[Dict[str, float]] = None,
    ) -> None:
        self._us_reer_cycle = us_reer_cycle
        self._sync_scores: Dict[str, float] = sync_scores or {}

    def suggest(
        self,
        position: CyclePosition,
        signals: CycleSignalSet,
    ) -> GeographicAllocation:
        usd_trend = _classify_usd_trend(signals, self._us_reer_cycle)

        tilts = _lookup(
            position.economic_phase,
            position.rate_environment,
            usd_trend,
        )

        scale = _confidence_scale(position.confidence)
        tilts = {k: _cap(v * scale) for k, v in tilts.items()}

        # Forward-looking sync adjustment: regions expected to expand are
        # nudged up; regions expected to contract are nudged down.
        # γ = 0.3 → max ±0.15 tilt shift at P=1.0 or P=0.0.
        if self._sync_scores:
            _SYNC_GAMMA = 0.3
            tilts = {
                k: _cap(v + _SYNC_GAMMA * (self._sync_scores.get(k, 0.5) - 0.5))
                for k, v in tilts.items()
            }

        return GeographicAllocation(
            north_america=tilts.get("north_america", 0.0),
            europe_devel=tilts.get("europe_devel", 0.0),
            japan=tilts.get("japan", 0.0),
            asia_pacific_devel=tilts.get("asia_pacific_devel", 0.0),
            em_asia=tilts.get("em_asia", 0.0),
            em_latam=tilts.get("em_latam", 0.0),
            em_emea=tilts.get("em_emea", 0.0),
        )
