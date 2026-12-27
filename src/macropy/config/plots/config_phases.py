"""Shared visual semantics for economic plots."""

PHASE_COLORS = {
    "expansion": "#2E8B57",
    "recovery": "#4DB6AC",
    "slowdown": "#F0A35E",
    "recession": "#C94C4C",
    "overheating": "#E67E22",
    "stagflation": "#A93226",
    "deflation": "#5DADE2",
    "unknown": "#A0A0A0",
}

PHASE_BACKGROUND_COLORS = {
    "expansion": "#D5F5E3",
    "recovery": "#E8F8F5",
    "slowdown": "#FDEBD0",
    "recession": "#F2D7D5",
    "overheating": "#FDEBD0",
    "stagflation": "#FADBD8",
    "deflation": "#D6EAF8",
    "unknown": "#F9F9F9",
}

SOURCE_COLORS = {
    "IMF": "#1F77B4",
    "IMF_QUARTERLY": "#17A2B8",
    "BIS": "#9467BD",
    "OECD": "#2CA02C",
}

FREQUENCY_STYLES = {
    "A": {"linestyle": "-", "linewidth": 2.0},
    "Q": {"linestyle": "--", "linewidth": 1.6},
}

__all__ = [
    "PHASE_COLORS",
    "PHASE_BACKGROUND_COLORS",
    "SOURCE_COLORS",
    "FREQUENCY_STYLES",
]
