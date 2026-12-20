"""Sector × macro-cycle knowledge base.

Encodes empirical relationships between GICS Level-1 sectors and the
four Economic Clock phases, the rate environment, and commodity trends.

Each entry in ``SECTOR_CYCLE_MAP`` maps a 3-tuple::

    (economic_phase, rate_environment, commodity_regime)

to a dict of ``{sector_name: tilt_score}`` where:

- ``economic_phase``   : "expansion" | "slowdown" | "contraction" | "recovery"
- ``rate_environment`` : "tightening" | "neutral" | "easing"
- ``commodity_regime`` : "boom" | "bust" | "neutral"

Tilt scale: −2 (strong UW) → 0 (neutral) → +2 (strong OW).

The engine uses a fall-back hierarchy:
  1. Exact 3-tuple match
  2. (phase, rate, "neutral")   – ignore commodity
  3. (phase, "neutral", "neutral") – phase only
  4. All-neutral fallback (all zeros)

Sources / academic basis:
- Fidelity's Business Cycle framework (2023 white paper)
- BofA Investment Clock research (Hamilton & Lunde)
- J.P. Morgan Asset Management "Guide to the Markets"
- IMF cross-country sector rotation analysis (WP/18/209)
"""

from __future__ import annotations

from typing import Dict, Tuple

# Alias for readability
_Phase = str
_Rate = str
_Comm = str
_Key = Tuple[_Phase, _Rate, _Comm]
_Tilts = Dict[str, float]

# ---------------------------------------------------------------------------
# Master sector × cycle map
# ---------------------------------------------------------------------------
# Rationale notes are inline for maintainability.

SECTOR_CYCLE_MAP: Dict[_Key, _Tilts] = {
    # ====================================================================
    # EXPANSION  (above-trend growth, rising inflation)
    # ====================================================================
    ("expansion", "neutral", "neutral"): {
        # Cyclicals lead: industrials, materials, consumer discretionary
        # Tech often outperforms in early/mid expansion
        "COMMUNICATION_SERVICES": 0.5,
        "CONSUMER_DISCRETIONARY": 1.5,
        "CONSUMER_STAPLES": -1.0,
        "ENERGY": 0.5,
        "FINANCIALS": 1.0,
        "HEALTH_CARE": -0.5,
        "INDUSTRIALS": 1.5,
        "INFORMATION_TECHNOLOGY": 1.5,
        "MATERIALS": 1.0,
        "REAL_ESTATE": 0.5,
        "UTILITIES": -1.5,
    },
    ("expansion", "tightening", "neutral"): {
        # Tightening compresses P/E multiples — quality growth defensives ok
        "COMMUNICATION_SERVICES": 0.0,
        "CONSUMER_DISCRETIONARY": 0.5,
        "CONSUMER_STAPLES": -0.5,
        "ENERGY": 1.0,
        "FINANCIALS": 2.0,  # banks benefit from curve steepness
        "HEALTH_CARE": 0.0,
        "INDUSTRIALS": 1.0,
        "INFORMATION_TECHNOLOGY": 0.0,
        "MATERIALS": 0.5,
        "REAL_ESTATE": -1.0,  # rate-sensitive
        "UTILITIES": -2.0,
    },
    ("expansion", "easing", "neutral"): {
        # Easing during expansion: risk-on in rate-sensitive sectors too
        "COMMUNICATION_SERVICES": 1.0,
        "CONSUMER_DISCRETIONARY": 2.0,
        "CONSUMER_STAPLES": -1.0,
        "ENERGY": 0.5,
        "FINANCIALS": 0.5,
        "HEALTH_CARE": -0.5,
        "INDUSTRIALS": 1.5,
        "INFORMATION_TECHNOLOGY": 2.0,
        "MATERIALS": 1.0,
        "REAL_ESTATE": 1.5,
        "UTILITIES": -0.5,
    },
    ("expansion", "neutral", "boom"): {
        # Commodity boom amplifies energy/materials outperformance
        "COMMUNICATION_SERVICES": 0.0,
        "CONSUMER_DISCRETIONARY": 1.0,
        "CONSUMER_STAPLES": -1.0,
        "ENERGY": 2.0,
        "FINANCIALS": 1.0,
        "HEALTH_CARE": -0.5,
        "INDUSTRIALS": 1.5,
        "INFORMATION_TECHNOLOGY": 0.5,
        "MATERIALS": 2.0,
        "REAL_ESTATE": 0.5,
        "UTILITIES": -1.5,
    },
    ("expansion", "neutral", "bust"): {
        # Commodity bust hurts EM and commodity producers
        "COMMUNICATION_SERVICES": 1.0,
        "CONSUMER_DISCRETIONARY": 1.5,
        "CONSUMER_STAPLES": 0.0,
        "ENERGY": -1.5,
        "FINANCIALS": 0.5,
        "HEALTH_CARE": 0.0,
        "INDUSTRIALS": 1.0,
        "INFORMATION_TECHNOLOGY": 2.0,
        "MATERIALS": -1.0,
        "REAL_ESTATE": 0.5,
        "UTILITIES": -1.0,
    },
    # ====================================================================
    # SLOWDOWN  (above-trend growth decelerating, inflation still elevated)
    # ====================================================================
    ("slowdown", "neutral", "neutral"): {
        "COMMUNICATION_SERVICES": 0.0,
        "CONSUMER_DISCRETIONARY": 0.0,
        "CONSUMER_STAPLES": 0.5,
        "ENERGY": 1.0,
        "FINANCIALS": 0.0,
        "HEALTH_CARE": 1.0,
        "INDUSTRIALS": 0.0,
        "INFORMATION_TECHNOLOGY": -0.5,
        "MATERIALS": 0.5,
        "REAL_ESTATE": -0.5,
        "UTILITIES": 0.5,
    },
    ("slowdown", "tightening", "neutral"): {
        # Classic late-cycle: energy/commodities peak; defensive rotation
        "COMMUNICATION_SERVICES": -0.5,
        "CONSUMER_DISCRETIONARY": -1.0,
        "CONSUMER_STAPLES": 1.5,
        "ENERGY": 2.0,
        "FINANCIALS": 0.5,  # inverted curve often hurts banks
        "HEALTH_CARE": 1.5,
        "INDUSTRIALS": -0.5,
        "INFORMATION_TECHNOLOGY": -1.0,
        "MATERIALS": 1.0,
        "REAL_ESTATE": -1.5,
        "UTILITIES": 0.0,
    },
    ("slowdown", "easing", "neutral"): {
        # Easing begins; duration/growth starts working again
        "COMMUNICATION_SERVICES": 0.5,
        "CONSUMER_DISCRETIONARY": 0.0,
        "CONSUMER_STAPLES": 1.0,
        "ENERGY": 0.5,
        "FINANCIALS": 0.0,
        "HEALTH_CARE": 1.0,
        "INDUSTRIALS": 0.0,
        "INFORMATION_TECHNOLOGY": 0.5,
        "MATERIALS": 0.0,
        "REAL_ESTATE": 0.5,
        "UTILITIES": 1.0,
    },
    ("slowdown", "neutral", "boom"): {
        "COMMUNICATION_SERVICES": -0.5,
        "CONSUMER_DISCRETIONARY": -0.5,
        "CONSUMER_STAPLES": 0.5,
        "ENERGY": 2.0,
        "FINANCIALS": -0.5,
        "HEALTH_CARE": 1.0,
        "INDUSTRIALS": 0.0,
        "INFORMATION_TECHNOLOGY": -1.0,
        "MATERIALS": 1.5,
        "REAL_ESTATE": -1.0,
        "UTILITIES": 0.0,
    },
    ("slowdown", "neutral", "bust"): {
        "COMMUNICATION_SERVICES": 0.5,
        "CONSUMER_DISCRETIONARY": 0.0,
        "CONSUMER_STAPLES": 1.5,
        "ENERGY": -1.0,
        "FINANCIALS": 0.0,
        "HEALTH_CARE": 2.0,
        "INDUSTRIALS": -0.5,
        "INFORMATION_TECHNOLOGY": 0.5,
        "MATERIALS": -0.5,
        "REAL_ESTATE": -0.5,
        "UTILITIES": 1.0,
    },
    # ====================================================================
    # CONTRACTION  (below-trend growth, falling / low inflation)
    # ====================================================================
    ("contraction", "neutral", "neutral"): {
        # Classic defensives; cash and short-duration are the real call
        "COMMUNICATION_SERVICES": 0.0,
        "CONSUMER_DISCRETIONARY": -1.5,
        "CONSUMER_STAPLES": 2.0,
        "ENERGY": -0.5,
        "FINANCIALS": -1.5,
        "HEALTH_CARE": 2.0,
        "INDUSTRIALS": -1.5,
        "INFORMATION_TECHNOLOGY": -1.0,
        "MATERIALS": -2.0,
        "REAL_ESTATE": -0.5,
        "UTILITIES": 1.5,
    },
    ("contraction", "easing", "neutral"): {
        # Easing in downturn — defensives hold; rate-sensitives begin recovery
        "COMMUNICATION_SERVICES": 0.5,
        "CONSUMER_DISCRETIONARY": -0.5,
        "CONSUMER_STAPLES": 1.5,
        "ENERGY": -1.0,
        "FINANCIALS": -0.5,
        "HEALTH_CARE": 2.0,
        "INDUSTRIALS": -1.0,
        "INFORMATION_TECHNOLOGY": -0.5,
        "MATERIALS": -1.5,
        "REAL_ESTATE": 0.5,
        "UTILITIES": 1.5,
    },
    ("contraction", "tightening", "neutral"): {
        # Tightening into contraction: severe negative — maximum defensiveness
        "COMMUNICATION_SERVICES": -0.5,
        "CONSUMER_DISCRETIONARY": -2.0,
        "CONSUMER_STAPLES": 2.0,
        "ENERGY": -1.0,
        "FINANCIALS": -2.0,
        "HEALTH_CARE": 2.0,
        "INDUSTRIALS": -2.0,
        "INFORMATION_TECHNOLOGY": -1.5,
        "MATERIALS": -2.0,
        "REAL_ESTATE": -1.5,
        "UTILITIES": 1.5,
    },
    ("contraction", "neutral", "boom"): {
        "COMMUNICATION_SERVICES": -0.5,
        "CONSUMER_DISCRETIONARY": -1.5,
        "CONSUMER_STAPLES": 1.5,
        "ENERGY": 1.0,
        "FINANCIALS": -1.5,
        "HEALTH_CARE": 1.5,
        "INDUSTRIALS": -1.0,
        "INFORMATION_TECHNOLOGY": -1.0,
        "MATERIALS": 0.5,
        "REAL_ESTATE": -1.0,
        "UTILITIES": 1.0,
    },
    ("contraction", "neutral", "bust"): {
        "COMMUNICATION_SERVICES": 0.0,
        "CONSUMER_DISCRETIONARY": -2.0,
        "CONSUMER_STAPLES": 2.0,
        "ENERGY": -1.5,
        "FINANCIALS": -2.0,
        "HEALTH_CARE": 2.0,
        "INDUSTRIALS": -1.5,
        "INFORMATION_TECHNOLOGY": -0.5,
        "MATERIALS": -2.0,
        "REAL_ESTATE": -1.0,
        "UTILITIES": 1.5,
    },
    # ====================================================================
    # RECOVERY  (below-trend growth re-accelerating, inflation low but rising)
    # ====================================================================
    ("recovery", "neutral", "neutral"): {
        # Earliest cyclicals lead: financials, discretionary, industrials
        "COMMUNICATION_SERVICES": 1.0,
        "CONSUMER_DISCRETIONARY": 2.0,
        "CONSUMER_STAPLES": -1.0,
        "ENERGY": 0.5,
        "FINANCIALS": 1.5,
        "HEALTH_CARE": -0.5,
        "INDUSTRIALS": 2.0,
        "INFORMATION_TECHNOLOGY": 1.5,
        "MATERIALS": 1.0,
        "REAL_ESTATE": 1.0,
        "UTILITIES": -1.5,
    },
    ("recovery", "easing", "neutral"): {
        "COMMUNICATION_SERVICES": 1.0,
        "CONSUMER_DISCRETIONARY": 2.0,
        "CONSUMER_STAPLES": -1.0,
        "ENERGY": 0.5,
        "FINANCIALS": 1.0,
        "HEALTH_CARE": 0.0,
        "INDUSTRIALS": 2.0,
        "INFORMATION_TECHNOLOGY": 2.0,
        "MATERIALS": 1.0,
        "REAL_ESTATE": 1.5,
        "UTILITIES": -0.5,
    },
    ("recovery", "tightening", "neutral"): {
        # Premature tightening: quality factors; reduce rate-sensitive exposure
        "COMMUNICATION_SERVICES": 0.5,
        "CONSUMER_DISCRETIONARY": 1.0,
        "CONSUMER_STAPLES": 0.0,
        "ENERGY": 1.0,
        "FINANCIALS": 1.5,
        "HEALTH_CARE": 0.5,
        "INDUSTRIALS": 1.0,
        "INFORMATION_TECHNOLOGY": 0.5,
        "MATERIALS": 0.5,
        "REAL_ESTATE": -1.0,
        "UTILITIES": -1.5,
    },
    ("recovery", "neutral", "boom"): {
        "COMMUNICATION_SERVICES": 0.5,
        "CONSUMER_DISCRETIONARY": 1.5,
        "CONSUMER_STAPLES": -0.5,
        "ENERGY": 2.0,
        "FINANCIALS": 1.0,
        "HEALTH_CARE": 0.0,
        "INDUSTRIALS": 1.5,
        "INFORMATION_TECHNOLOGY": 1.0,
        "MATERIALS": 2.0,
        "REAL_ESTATE": 0.5,
        "UTILITIES": -1.5,
    },
    ("recovery", "neutral", "bust"): {
        "COMMUNICATION_SERVICES": 1.0,
        "CONSUMER_DISCRETIONARY": 2.0,
        "CONSUMER_STAPLES": -0.5,
        "ENERGY": -1.0,
        "FINANCIALS": 1.5,
        "HEALTH_CARE": 0.0,
        "INDUSTRIALS": 1.5,
        "INFORMATION_TECHNOLOGY": 2.0,
        "MATERIALS": 0.0,
        "REAL_ESTATE": 1.0,
        "UTILITIES": -1.0,
    },
}

# ---------------------------------------------------------------------------
# Commodity sector overlay
# ---------------------------------------------------------------------------
# Additional tilt applied on top of the base map when a clear commodity
# trend is identified.  Additive; capped at ±2 by the engine.

COMMODITY_SECTOR_OVERLAY: Dict[str, Dict[str, float]] = {
    "energy_boom": {
        "ENERGY": +1.0,
        "MATERIALS": +0.5,
        "UTILITIES": -0.5,
    },
    "energy_bust": {
        "ENERGY": -1.0,
        "MATERIALS": -0.5,
    },
    "metals_boom": {
        "MATERIALS": +1.0,
        "INDUSTRIALS": +0.5,
        "ENERGY": +0.3,
    },
    "metals_bust": {
        "MATERIALS": -1.0,
        "INDUSTRIALS": -0.3,
    },
    "food_boom": {
        "CONSUMER_STAPLES": -0.5,  # input cost headwind
        "MATERIALS": +0.5,
    },
    "food_bust": {
        "CONSUMER_STAPLES": +0.5,  # input cost tailwind
    },
}
