"""Economic clock plot � 2D growth-inflation quadrant chart with trajectory arrows.

The chart places each (country, year) as a dot on a growth (x-axis) vs
inflation (y-axis) plane with quadrant shading and optional trajectory arrows
connecting consecutive years.  Designed for the ``EconomicClock.classify()``
output.

Example
-------
>>> from macropy.analysis.economic.economic_clock import EconomicClock
>>> from macropy.plots.economic.economic_clock import plot_economic_clock
>>> clock = EconomicClock(panel)
>>> df = clock.classify()
>>> fig = plot_economic_clock(df, highlight_country="US", show=True)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config.analysis.config_analysis import REGIME_THRESHOLDS
from macropy.config.plots.config_base import (
    FIGURE_SIZE_WIDE,
    PALETTE_CATEGORICAL,
)
from macropy.config.plots.config_phases import PHASE_BACKGROUND_COLORS
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = ["plot_economic_clock"]

# -------------------------------------------------------------------------
# Quadrant fill colours
# -------------------------------------------------------------------------
_QUADRANT_COLORS: dict[str, str] = dict(PHASE_BACKGROUND_COLORS)


def plot_economic_clock(
    clock_df: pd.DataFrame,
    thresholds: Optional[dict] = None,
    highlight_country: Optional[str] = None,
    countries: Optional[Sequence[str]] = None,
    arrow_years: int = 3,
    last_n_years: Optional[int] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = "Economic Clock",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Plot the 2D economic clock scatter with quadrant shading and arrows.

    Parameters
    ----------
    clock_df:
        Output of ``EconomicClock.classify()`` � MultiIndex ``(REF_AREA,
        TIME_PERIOD)`` with columns ``growth_gap``, ``inflation_gap``,
        ``quadrant``.
    thresholds:
        Dict overriding any subset of ``REGIME_THRESHOLDS``.  Used only
        to draw the dividing lines; the quadrant labels in *clock_df* are
        already computed.
    highlight_country:
        A single REF_AREA code whose trajectory is drawn as a bold coloured
        path with a star marker on the most recent year.
    countries:
        Subset of REF_AREA codes to include.  Defaults to all.
    arrow_years:
        Number of most-recent years for which trajectory arrows are drawn
        per country (default 3).
    last_n_years:
        If set, scatter dots for **non-highlight** countries are restricted to
        the most recent *last_n_years* observations.  The highlight country
        always shows all dots.  ``None`` (default) shows all years.
    figsize:
        Figure size (width, height) in inches.
    title:
        Axes title.
    save_path, show:
        Standard output kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    merged = {**REGIME_THRESHOLDS, **(thresholds or {})}
    g_thr = merged["growth_threshold"]
    inf_low = merged["inflation_low"]
    inf_high = merged["inflation_high"]

    df = clock_df.copy()
    if countries is not None:
        available = df.index.get_level_values(0).unique()
        missing = set(countries) - set(available)
        if missing:
            logger.warning("Countries not found in clock_df: %s", missing)
        df = df.loc[df.index.get_level_values(0).isin(countries)]

    if df.empty:
        raise ValueError("No data to plot after filtering.")

    fig, ax = make_figure(ax, figsize or FIGURE_SIZE_WIDE)

    # ------------------------------------------------------------------
    # Quadrant shading
    # ------------------------------------------------------------------
    x_min = df["growth_gap"].min() - 1
    x_max = df["growth_gap"].max() + 1
    y_min = df["inflation_gap"].min() - 1
    y_max = df["inflation_gap"].max() + 1

    _fill_quadrants(ax, g_thr, inf_low, inf_high, x_min, x_max, y_min, y_max)

    # ------------------------------------------------------------------
    # Dividing lines
    # ------------------------------------------------------------------
    ax.axvline(g_thr, color="#888888", linewidth=0.8, linestyle="--", zorder=3)
    ax.axhline(inf_low, color="#888888", linewidth=0.8, linestyle=":", zorder=3)
    ax.axhline(inf_high, color="#888888", linewidth=0.8, linestyle=":", zorder=3)

    # ------------------------------------------------------------------
    # Scatter dots (all countries)
    # ------------------------------------------------------------------
    palette = list(PALETTE_CATEGORICAL)
    country_list = df.index.get_level_values(0).unique().tolist()
    color_map = {c: palette[i % len(palette)] for i, c in enumerate(country_list)}

    for country, grp in df.groupby(level=0):
        grp = grp.sort_index(level=1)

        is_highlight = country == highlight_country
        color = "royalblue" if is_highlight else color_map[country]
        alpha = 0.85 if is_highlight else 0.35
        zorder = 5 if is_highlight else 2
        s = 60 if is_highlight else 25

        # For non-highlight countries, optionally limit scatter to recent years
        plot_grp = grp
        if last_n_years is not None and not is_highlight:
            plot_grp = grp.iloc[-last_n_years:]

        xs_plot = plot_grp["growth_gap"].values
        ys_plot = plot_grp["inflation_gap"].values
        ax.scatter(xs_plot, ys_plot, color=color, alpha=alpha, s=s, zorder=zorder)

        # Trajectory arrows always use the full recent window (arrow_years)
        xs = grp["growth_gap"].values
        ys = grp["inflation_gap"].values
        n = len(xs)
        start = max(0, n - arrow_years - 1)
        for i in range(start, n - 1):
            xs[i + 1] - xs[i]
            ys[i + 1] - ys[i]
            ax.annotate(
                "",
                xy=(xs[i + 1], ys[i + 1]),
                xytext=(xs[i], ys[i]),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    alpha=0.6 if is_highlight else 0.2,
                    lw=1.5 if is_highlight else 0.8,
                ),
                zorder=zorder,
            )

        # Star on the most recent non-NaN observation
        valid_mask = ~np.isnan(xs) & ~np.isnan(ys)
        if valid_mask.any():
            ax.scatter(
                xs[valid_mask][-1],
                ys[valid_mask][-1],
                marker="*",
                color=color,
                s=160 if is_highlight else 60,
                zorder=zorder + 1,
            )

    # ------------------------------------------------------------------
    # Quadrant labels
    # ------------------------------------------------------------------
    _annotate_quadrants(ax, g_thr, inf_low, inf_high, x_min, x_max, y_min, y_max)

    # ------------------------------------------------------------------
    # Legend � all countries, placed below x-axis
    # ------------------------------------------------------------------
    legend_handles = []
    for country in country_list:
        c = "royalblue" if country == highlight_country else color_map[country]
        label = f"{country} ★" if country == highlight_country else country
        legend_handles.append(
            mpatches.Patch(facecolor=c, edgecolor="none", label=label)
        )
    if legend_handles:
        ncol = min(len(legend_handles), 6)
        ax.legend(
            handles=legend_handles,
            fontsize=8,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=ncol,
            frameon=False,
        )

    # ------------------------------------------------------------------
    # Labels and style
    # ------------------------------------------------------------------
    ax.set_xlabel("GDP growth (%)", fontsize=10)
    ax.set_ylabel("CPI inflation (%)", fontsize=10)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(title, fontsize=12, fontweight="bold")
    apply_style(ax)
    add_watermark(fig)
    fig.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


# -------------------------------------------------------------------------
# Private helpers
# -------------------------------------------------------------------------


def _fill_quadrants(
    ax: Axes,
    g_thr: float,
    inf_low: float,
    inf_high: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    """Fill the six quadrant regions with soft background colours."""
    regions = [
        # (x0, x1, y0, y1, quadrant_key)
        (g_thr, x_max, inf_high, y_max, "overheating"),  # right, top-top
        (g_thr, x_max, inf_low, inf_high, "expansion"),  # right, middle
        (g_thr, x_max, y_min, inf_low, "recovery"),  # right, bottom
        (x_min, g_thr, inf_high, y_max, "stagflation"),  # left, top-top
        (x_min, g_thr, inf_low, inf_high, "recession"),  # left, middle
        (x_min, g_thr, y_min, inf_low, "deflation"),  # left, bottom
    ]
    for x0, x1, y0, y1, key in regions:
        ax.fill_betweenx(
            [y0, y1],
            x0,
            x1,
            color=_QUADRANT_COLORS.get(key, "#f9f9f9"),
            alpha=0.4,
            zorder=0,
        )


def _annotate_quadrants(
    ax: Axes,
    g_thr: float,
    inf_low: float,
    inf_high: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    """Add faint quadrant name text in the corner of each region."""
    labels_pos = [
        # (x, y, label, ha, va)
        (
            x_max * 0.9 + g_thr * 0.1,
            (inf_high + y_max) / 2,
            "Overheating",
            "right",
            "center",
        ),
        (
            x_max * 0.9 + g_thr * 0.1,
            (inf_low + inf_high) / 2,
            "Expansion",
            "right",
            "center",
        ),
        (
            x_max * 0.9 + g_thr * 0.1,
            (y_min + inf_low) / 2,
            "Recovery",
            "right",
            "center",
        ),
        (
            x_min * 0.9 + g_thr * 0.1,
            (inf_high + y_max) / 2,
            "Stagflation",
            "left",
            "center",
        ),
        (
            x_min * 0.9 + g_thr * 0.1,
            (inf_low + inf_high) / 2,
            "Recession",
            "left",
            "center",
        ),
        (
            x_min * 0.9 + g_thr * 0.1,
            (y_min + inf_low) / 2,
            "Deflation",
            "left",
            "center",
        ),
    ]
    for x, y, label, ha, va in labels_pos:
        ax.text(
            x,
            y,
            label,
            ha=ha,
            va=va,
            fontsize=8,
            color="#888888",
            alpha=0.7,
            zorder=1,
        )
