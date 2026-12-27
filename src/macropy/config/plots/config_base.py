"""Shared visual style configuration for all macropy plots.

All per-analyzer configs (config_plots_income, config_plots_savings, …)
inherit from these defaults.  Override individual keys in a plot function
by passing keyword arguments.
"""

from typing import Any, Dict, List, Tuple

# =============================================================================
# FIGURE GEOMETRY
# =============================================================================

#: Default (width, height) in inches for a single-panel figure.
FIGURE_SIZE: Tuple[int, int] = (12, 5)

#: Default (width, height) for tall single-panel figures (e.g., bar breakdowns).
FIGURE_SIZE_TALL: Tuple[int, int] = (10, 6)

#: Default (width, height) for wide double-panel figures.
FIGURE_SIZE_WIDE: Tuple[int, int] = (14, 5)

#: Screen resolution (dots per inch).  150 is crisp on HiDPI displays.
DPI_SCREEN: int = 150

#: Export resolution for saving to disk.
DPI_EXPORT: int = 200

#: Padding (fraction of axis width/height) around the plot area.
TIGHT_LAYOUT_PAD: float = 1.5

# =============================================================================
# TYPOGRAPHY
# =============================================================================

FONT_CONFIG: Dict[str, Any] = {
    "family": "sans-serif",
    "title_size": 13,
    "label_size": 10,
    "tick_size": 9,
    "annotation_size": 8,
    "legend_size": 9,
    "title_weight": "bold",
}

# =============================================================================
# COLOR PALETTE
# =============================================================================

#: Primary sequential palette — used when a single series needs shading levels.
#: Ordered light → dark.
PALETTE_PRIMARY: List[str] = [
    "#cce5f6",  # lightest blue
    "#90c8ed",
    "#4fa3d8",
    "#1d7bbf",  # base blue
    "#155d96",
    "#0e3f6b",  # darkest
]

#: Categorical palette — used for multi-series / multi-category plots.
#: 10 distinct, colour-blind-aware hues.
PALETTE_CATEGORICAL: List[str] = [
    "#1d7bbf",  # blue
    "#e07b39",  # orange
    "#3aaa6e",  # green
    "#c0392b",  # red
    "#8e44ad",  # purple
    "#16a085",  # teal
    "#d4ac0d",  # yellow-gold
    "#2c3e50",  # charcoal
    "#f08080",  # light coral
    "#7dcea0",  # light green
]

#: Positive / negative sentiment colors.
COLOR_POSITIVE: str = "#3aaa6e"  # green
COLOR_NEGATIVE: str = "#c0392b"  # red
COLOR_NEUTRAL: str = "#7f8c8d"  # grey
COLOR_ACCENT: str = "#e07b39"  # orange (highlight / emphasis)

#: Background and spine colors.
COLOR_BACKGROUND: str = "#ffffff"
COLOR_GRID: str = "#e8e8e8"
COLOR_SPINE: str = "#cccccc"

# =============================================================================
# AXES & GRID STYLE
# =============================================================================

AXES_CONFIG: Dict[str, Any] = {
    # Spines to keep visible (top/right removed for cleaner look)
    "spines_visible": ["left", "bottom"],
    "spines_hidden": ["top", "right"],
    # Grid
    "grid_axis": "y",  # horizontal grid lines only
    "grid_linestyle": "--",
    "grid_linewidth": 0.6,
    "grid_alpha": 0.7,
    # Ticks
    "tick_length": 3,
    "tick_width": 0.8,
    "tick_direction": "out",
}

# =============================================================================
# DATE AXIS
# =============================================================================

DATE_FORMAT: str = "%b %Y"  # e.g. "Mar 2026"
DATE_ROTATION: int = 30  # degrees of x-tick rotation
DATE_HA: str = "right"  # horizontal alignment of rotated labels

# =============================================================================
# LEGEND
# =============================================================================

LEGEND_CONFIG: Dict[str, Any] = {
    "frameon": True,
    "framealpha": 0.85,
    "edgecolor": COLOR_SPINE,
    "loc": "best",
    "ncol": 1,
}

# =============================================================================
# ANNOTATION
# =============================================================================

ANNOTATION_CONFIG: Dict[str, Any] = {
    "bbox_style": "round,pad=0.3",
    "bbox_alpha": 0.8,
    "bbox_facecolor": "#ffffff",
    "bbox_edgecolor": COLOR_SPINE,
    "arrowstyle": "->",
    "arrow_color": COLOR_NEUTRAL,
}

# =============================================================================
# WATERMARK / BRANDING
# =============================================================================

#: Text printed faintly in the bottom-right corner of every figure.
WATERMARK_TEXT: str = "macropy"
WATERMARK_ALPHA: float = 0.12
WATERMARK_FONTSIZE: int = 9
