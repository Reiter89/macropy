"""Shared plot helpers for all macropy plot modules.

All per-analyzer modules (plots/income.py, plots/savings.py, …) import
their building blocks from here.  Nothing in this module knows about any
specific analyzer.

Public API
----------
apply_style(ax)
    Apply the standard macropy spine / grid / tick style to an Axes.

fmt_date_axis(ax, rotation, fmt)
    Format the x-axis of an Axes as dates.

make_figure(ax, figsize)
    Return a (fig, ax) pair — creates one if ax is None, reuses if provided.

add_watermark(fig)
    Add the faint branding text to the bottom-right of a figure.

add_currency_label(ax, currency, axis)
    Add a currency prefix to an axis label (e.g. "CHF" on the y-axis).

save_or_show(fig, path, show, dpi)
    Save to disk and / or call plt.show() based on flags.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config.plots.config_plots_base import (
    AXES_CONFIG,
    COLOR_BACKGROUND,
    COLOR_GRID,
    COLOR_SPINE,
    DATE_FORMAT,
    DATE_HA,
    DATE_ROTATION,
    DPI_EXPORT,
    FIGURE_SIZE,
    FONT_CONFIG,
    TIGHT_LAYOUT_PAD,
    WATERMARK_ALPHA,
    WATERMARK_FONTSIZE,
    WATERMARK_TEXT,
)

logger = logging.getLogger(__name__)

__all__ = [
    "apply_style",
    "fmt_date_axis",
    "make_figure",
    "add_watermark",
    "add_currency_label",
    "save_or_show",
]

_rcparams_applied: bool = False


def _apply_global_rcparams() -> None:
    """Apply macropy rcParams once, on first figure creation.

    Called lazily from :func:`make_figure` so importing this module has no
    side-effect on the caller's matplotlib style.
    """
    global _rcparams_applied
    if _rcparams_applied:
        return
    matplotlib.rcParams.update(
        {
            "font.family": FONT_CONFIG["family"],
            "font.size": FONT_CONFIG["label_size"],
            "axes.titlesize": FONT_CONFIG["title_size"],
            "axes.titleweight": FONT_CONFIG["title_weight"],
            "axes.labelsize": FONT_CONFIG["label_size"],
            "xtick.labelsize": FONT_CONFIG["tick_size"],
            "ytick.labelsize": FONT_CONFIG["tick_size"],
            "legend.fontsize": FONT_CONFIG["legend_size"],
            "figure.facecolor": COLOR_BACKGROUND,
            "axes.facecolor": COLOR_BACKGROUND,
            "axes.edgecolor": COLOR_SPINE,
            "grid.color": COLOR_GRID,
            "grid.linestyle": AXES_CONFIG["grid_linestyle"],
            "grid.linewidth": AXES_CONFIG["grid_linewidth"],
            "grid.alpha": AXES_CONFIG["grid_alpha"],
        }
    )
    _rcparams_applied = True


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def apply_style(ax: Axes) -> None:
    """Apply the standard macropy spine / grid / tick style.

    Modifies *ax* in place; returns None so call-sites stay clean.
    """
    # Spines
    for spine in AXES_CONFIG["spines_hidden"]:
        ax.spines[spine].set_visible(False)
    for spine in AXES_CONFIG["spines_visible"]:
        ax.spines[spine].set_color(COLOR_SPINE)

    # Grid
    ax.grid(
        axis=AXES_CONFIG["grid_axis"],
        linestyle=AXES_CONFIG["grid_linestyle"],
        linewidth=AXES_CONFIG["grid_linewidth"],
        alpha=AXES_CONFIG["grid_alpha"],
    )
    ax.set_axisbelow(True)

    # Ticks
    ax.tick_params(
        length=AXES_CONFIG["tick_length"],
        width=AXES_CONFIG["tick_width"],
        direction=AXES_CONFIG["tick_direction"],
    )


def fmt_date_axis(
    ax: Axes,
    rotation: int = DATE_ROTATION,
    fmt: str = DATE_FORMAT,
    ha: str = DATE_HA,
) -> None:
    """Format the x-axis of *ax* as a date axis.

    Args:
        ax: Target axes.
        rotation: Angle in degrees for tick labels.
        fmt: :func:`strftime` format string.
        ha: Horizontal alignment of tick labels.
    """
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    plt.setp(ax.get_xticklabels(), rotation=rotation, ha=ha)
    ax.figure.autofmt_xdate(rotation=rotation, ha=ha)


def make_figure(
    ax: Optional[Axes],
    figsize: Optional[Tuple[int, int]],
) -> Tuple[Figure, Axes]:
    """Return a *(fig, ax)* pair.

    If *ax* is provided the existing figure is reused (for subplot grids).
    If *ax* is None a new figure is created with *figsize* (or the default).

    Args:
        ax: Existing axes to draw into, or None to create a new figure.
        figsize: (width, height) in inches; falls back to ``FIGURE_SIZE``.

    Returns:
        Tuple of (Figure, Axes).
    """
    _apply_global_rcparams()
    if ax is not None:
        return ax.figure, ax  # type: ignore[return-value]
    fig, new_ax = plt.subplots(figsize=figsize or FIGURE_SIZE)
    fig.set_facecolor(COLOR_BACKGROUND)
    return fig, new_ax


def add_watermark(fig: Figure) -> None:
    """Add faint branding text to the bottom-right of *fig*."""
    fig.text(
        0.99,
        0.01,
        WATERMARK_TEXT,
        ha="right",
        va="bottom",
        fontsize=WATERMARK_FONTSIZE,
        alpha=WATERMARK_ALPHA,
        transform=fig.transFigure,
    )


def add_currency_label(
    ax: Axes,
    currency: str,
    axis: str = "y",
) -> None:
    """Prepend *currency* to the current axis label.

    Args:
        ax: Target axes.
        currency: Currency code, e.g. ``"CHF"`` or ``"EUR"``.
        axis: ``"x"`` or ``"y"``.
    """
    if axis == "y":
        current = ax.get_ylabel()
        ax.set_ylabel(f"{currency}  {current}".strip())
    else:
        current = ax.get_xlabel()
        ax.set_xlabel(f"{currency}  {current}".strip())


def save_or_show(
    fig: Figure,
    path: Optional[Union[str, Path]] = None,
    show: bool = False,
    dpi: int = DPI_EXPORT,
) -> None:
    """Save and / or display *fig*.

    Args:
        fig: The figure to handle.
        path: File path to save to.  Supports any format matplotlib accepts
            (.png, .svg, .pdf, …).  ``None`` skips saving.
        show: Call :func:`plt.show` when True.  Typically False in scripts /
            batch runs and True in interactive sessions.
        dpi: Resolution when saving.  Ignored for vector formats.
    """
    fig.tight_layout(pad=TIGHT_LAYOUT_PAD)

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        logger.debug("Figure saved to %s", path)

    if show:
        plt.show()
