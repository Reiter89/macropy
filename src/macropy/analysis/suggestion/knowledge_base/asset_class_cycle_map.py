"""Asset-class × macro/financial cycle knowledge base.

Maps ``(economic_phase, financial_cycle_phase, rate_environment)`` tuples to
a dict of ``{asset_class: tilt_score}`` in the range −2 to +2.

Asset classes
-------------
- ``gov_bonds_long``  : long-duration sovereign bonds (10Y+)
- ``gov_bonds_short`` : short-duration sovereign bonds / T-bills (1–3Y)
- ``equities_broad``  : global equities (broad market cap index)
- ``commodities``     : broad commodity basket (BCOM / GSCI style)
- ``real_estate``     : listed real estate (REITs)
- ``cash``            : money market / overnight deposits
- ``fx_usd``          : US dollar vs. rest of world (+ve = OW USD)

Lookup fall-back hierarchy (same as sector map):
  1. Exact 3-tuple
  2. (econ_phase, fin_phase, "neutral")
  3. (econ_phase, "neutral", "neutral")
  4. ("neutral", "neutral", "neutral")  → all zeros

Sources: Bridgewater All Weather framework; PIMCO Asset Allocation;
         Vanguard multi-asset letter (2023); Bank of England QE literature.
"""

from __future__ import annotations

from typing import Dict, Tuple

_Key = Tuple[str, str, str]  # (econ_phase, financial_phase, rate_env)
_Tilts = Dict[str, float]

ASSET_CLASS_CYCLE_MAP: Dict[_Key, _Tilts] = {
    # ====================================================================
    # EXPANSION (econ) × EXPANSION (financial)
    # ====================================================================
    ("expansion", "expansion", "neutral"): {
        "gov_bonds_long": -0.5,  # rising yields = headwind for duration
        "gov_bonds_short": 0.5,
        "equities_broad": 2.0,
        "commodities": 1.0,
        "real_estate": 0.5,
        "cash": -1.0,
        "fx_usd": -0.5,  # risk-on = mild USD weakness
    },
    ("expansion", "expansion", "tightening"): {
        "gov_bonds_long": -1.5,
        "gov_bonds_short": 1.0,
        "equities_broad": 1.0,
        "commodities": 1.5,
        "real_estate": -0.5,
        "cash": 0.5,
        "fx_usd": 0.5,
    },
    ("expansion", "expansion", "easing"): {
        "gov_bonds_long": 0.5,
        "gov_bonds_short": 0.0,
        "equities_broad": 2.0,
        "commodities": 0.5,
        "real_estate": 1.5,
        "cash": -1.5,
        "fx_usd": -1.0,
    },
    ("expansion", "peak", "neutral"): {
        "gov_bonds_long": -1.0,
        "gov_bonds_short": 0.5,
        "equities_broad": 1.5,
        "commodities": 2.0,
        "real_estate": -0.5,
        "cash": 0.0,
        "fx_usd": 0.0,
    },
    ("expansion", "peak", "tightening"): {
        "gov_bonds_long": -2.0,
        "gov_bonds_short": 1.5,
        "equities_broad": 0.5,
        "commodities": 2.0,
        "real_estate": -1.5,
        "cash": 1.5,
        "fx_usd": 1.0,
    },
    # ====================================================================
    # SLOWDOWN (econ) × PEAK / CONTRACTION (financial)
    # ====================================================================
    ("slowdown", "peak", "neutral"): {
        "gov_bonds_long": 0.5,
        "gov_bonds_short": 0.5,
        "equities_broad": 0.0,
        "commodities": 1.0,
        "real_estate": -0.5,
        "cash": 0.5,
        "fx_usd": 0.5,
    },
    ("slowdown", "peak", "tightening"): {
        "gov_bonds_long": -0.5,
        "gov_bonds_short": 1.5,
        "equities_broad": -0.5,
        "commodities": 1.0,
        "real_estate": -1.5,
        "cash": 1.5,
        "fx_usd": 1.0,
    },
    ("slowdown", "contraction", "neutral"): {
        "gov_bonds_long": 1.5,
        "gov_bonds_short": 1.0,
        "equities_broad": -0.5,
        "commodities": 0.0,
        "real_estate": -1.0,
        "cash": 1.0,
        "fx_usd": 0.5,
    },
    ("slowdown", "contraction", "tightening"): {
        "gov_bonds_long": 0.5,
        "gov_bonds_short": 2.0,
        "equities_broad": -1.0,
        "commodities": -0.5,
        "real_estate": -2.0,
        "cash": 2.0,
        "fx_usd": 1.0,
    },
    ("slowdown", "contraction", "easing"): {
        "gov_bonds_long": 2.0,
        "gov_bonds_short": 0.5,
        "equities_broad": 0.0,
        "commodities": -0.5,
        "real_estate": 0.5,
        "cash": 0.0,
        "fx_usd": -0.5,
    },
    # ====================================================================
    # CONTRACTION (econ) × CONTRACTION / TROUGH (financial)
    # ====================================================================
    ("contraction", "contraction", "neutral"): {
        "gov_bonds_long": 2.0,
        "gov_bonds_short": 1.5,
        "equities_broad": -1.5,
        "commodities": -1.0,
        "real_estate": -1.5,
        "cash": 2.0,
        "fx_usd": 1.0,
    },
    ("contraction", "contraction", "easing"): {
        "gov_bonds_long": 2.0,
        "gov_bonds_short": 1.0,
        "equities_broad": -0.5,
        "commodities": -0.5,
        "real_estate": 0.0,
        "cash": 1.0,
        "fx_usd": 0.0,
    },
    ("contraction", "contraction", "tightening"): {
        "gov_bonds_long": 0.0,
        "gov_bonds_short": 2.0,
        "equities_broad": -2.0,
        "commodities": -1.5,
        "real_estate": -2.0,
        "cash": 2.0,
        "fx_usd": 1.5,
    },
    ("contraction", "trough", "neutral"): {
        "gov_bonds_long": 1.5,
        "gov_bonds_short": 0.5,
        "equities_broad": 0.5,
        "commodities": -0.5,
        "real_estate": 0.5,
        "cash": 0.5,
        "fx_usd": -0.5,
    },
    ("contraction", "trough", "easing"): {
        "gov_bonds_long": 2.0,
        "gov_bonds_short": 0.0,
        "equities_broad": 1.0,
        "commodities": 0.0,
        "real_estate": 1.0,
        "cash": -0.5,
        "fx_usd": -1.0,
    },
    # ====================================================================
    # RECOVERY (econ) × TROUGH / EXPANSION (financial)
    # ====================================================================
    ("recovery", "trough", "neutral"): {
        "gov_bonds_long": 1.0,
        "gov_bonds_short": 0.0,
        "equities_broad": 1.5,
        "commodities": 0.5,
        "real_estate": 1.0,
        "cash": -1.0,
        "fx_usd": -0.5,
    },
    ("recovery", "trough", "easing"): {
        "gov_bonds_long": 1.5,
        "gov_bonds_short": -0.5,
        "equities_broad": 2.0,
        "commodities": 0.5,
        "real_estate": 1.5,
        "cash": -1.5,
        "fx_usd": -1.0,
    },
    ("recovery", "expansion", "neutral"): {
        "gov_bonds_long": 0.0,
        "gov_bonds_short": 0.0,
        "equities_broad": 2.0,
        "commodities": 1.0,
        "real_estate": 1.0,
        "cash": -1.0,
        "fx_usd": -0.5,
    },
    ("recovery", "expansion", "easing"): {
        "gov_bonds_long": 0.5,
        "gov_bonds_short": -0.5,
        "equities_broad": 2.0,
        "commodities": 1.0,
        "real_estate": 2.0,
        "cash": -2.0,
        "fx_usd": -1.0,
    },
    ("recovery", "expansion", "tightening"): {
        "gov_bonds_long": -1.0,
        "gov_bonds_short": 1.0,
        "equities_broad": 1.5,
        "commodities": 1.0,
        "real_estate": -0.5,
        "cash": 0.0,
        "fx_usd": 0.5,
    },
    # ====================================================================
    # Fallback neutral
    # ====================================================================
    ("neutral", "neutral", "neutral"): {
        "gov_bonds_long": 0.0,
        "gov_bonds_short": 0.0,
        "equities_broad": 0.0,
        "commodities": 0.0,
        "real_estate": 0.0,
        "cash": 0.0,
        "fx_usd": 0.0,
    },
}
