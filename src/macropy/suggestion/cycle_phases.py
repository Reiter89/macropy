"""Cycle-phase mappings and probability-weighted blending primitives."""

from typing import Dict, Tuple

# Phases included in the probability-weighted blend ("unknown" is excluded).
BLEND_PHASES: Tuple[str, ...] = (
    "expansion",
    "overheating",
    "stagflation",
    "recession",
    "recovery",
)

# ``PhaseForecast`` uses a five-state, growth/inflation taxonomy whereas the
# allocation knowledge bases use the four Economic Clock quadrants.  Keep the
# five-state forecast visible to callers and translate only when looking up
# allocation tilts.
FORECAST_TO_ALLOCATION_PHASE: Dict[str, str] = {
    "expansion": "expansion",
    "overheating": "expansion",
    "stagflation": "slowdown",
    "recession": "contraction",
    "recovery": "recovery",
}


def allocation_phase(phase: str) -> str:
    """Return the four-state allocation equivalent of a forecast phase."""
    return FORECAST_TO_ALLOCATION_PHASE.get(phase, phase)


def blend(
    tilts_per_phase: Dict[str, Dict[str, float]],
    phase_probs: Dict[str, float],
) -> Tuple[Dict[str, float], float]:
    """Probability-weighted blend of per-phase tilt dicts.

    Returns ``(blended_tilts, allocation_uncertainty)`` where
    *allocation_uncertainty* is the mean field-level weighted standard
    deviation — a scalar measure of how sensitive the allocation is to
    phase uncertainty.
    """
    total = sum(phase_probs.get(p, 0.0) for p in tilts_per_phase)
    if total <= 0.0:
        return next(iter(tilts_per_phase.values()), {}), 0.0
    w = {p: phase_probs.get(p, 0.0) / total for p in tilts_per_phase}

    all_keys: set = set()
    for d in tilts_per_phase.values():
        all_keys.update(d.keys())

    blended: Dict[str, float] = {
        k: sum(w[p] * tilts_per_phase[p].get(k, 0.0) for p in tilts_per_phase)
        for k in all_keys
    }

    # Mean field-level weighted std dev.
    field_wstds = []
    for k in all_keys:
        m = blended[k]
        var = sum(
            w[p] * (tilts_per_phase[p].get(k, 0.0) - m) ** 2 for p in tilts_per_phase
        )
        field_wstds.append(var**0.5)
    uncertainty = sum(field_wstds) / len(field_wstds) if field_wstds else 0.0
    return blended, uncertainty
