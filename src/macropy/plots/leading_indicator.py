"""Composite Leading Indicator plot.

Functions
---------
plot_composite_leading_indicator
    Line chart of composite score per country with phase-band shading,
    threshold line, and optional individual indicator traces.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from macropy.config.config_economic_analysis import RECESSION_THRESHOLD
from macropy.config.plots.config_plots_base import (
    COLOR_NEGATIVE,
    COLOR_POSITIVE,
    PALETTE_CATEGORICAL,
)
from macropy.plots.base import add_watermark, apply_style, save_or_show

logger = logging.getLogger(__name__)

__all__ = ["plot_composite_leading_indicator"]

# Phase band colours (low alpha fill)
_PHASE_FILL: dict[str, str] = {
    "expansion": COLOR_POSITIVE,
    "recovery": "#82e0aa",
    "overheating": "#f39c12",
    "slowdown": "#f0b27a",
    "stagflation": "#e74c3c",
    "recession": COLOR_NEGATIVE,
    "deflation": "#5dade2",
}


def plot_composite_leading_indicator(
    cli: "CompositeLeadingIndicator",  # noqa: F821
    countries: Optional[Sequence[str]] = None,
    horizon: Optional[int] = None,
    phase: Optional[str] = None,
    regimes: Optional[pd.Series] = None,
    threshold: Optional[float] = None,
    show_individual: bool = True,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Line chart of composite recession-risk score over time.

    One panel per country.  The composite score is drawn as a solid line;
    individual indicator scores as lighter, thinner lines.  A horizontal
    threshold line (default 0.5) marks the alert boundary.  If *regimes* is
    supplied, historical phase bands are shaded in the background.

    Parameters
    ----------
    cli:
        A fitted :class:`~macropy.analysis.CompositeLeadingIndicator`.
    countries:
        Subset of REF_AREA codes to plot.  Defaults to all fitted countries.
    horizon:
        Which horizon's score to display.  Defaults to the first horizon in
        ``cli.horizons``.
    phase:
        Multiclass mode only.  The phase whose probability to use as the main
        line.  When ``None`` (default) all phases are drawn as separate
        coloured lines.  Ignored in binary mode.
    regimes:
        Optional MultiIndex Series ``(REF_AREA, TIME_PERIOD)`` → phase label
        used for background shading.
    threshold:
        Alert threshold line.  Defaults to :data:`RECESSION_THRESHOLD`.
    show_individual:
        Whether to draw per-indicator traces (default ``True``).
    figsize:
        Figure size.  Scales with the number of countries.
    save_path, show:
        Standard output kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    scores = cli.predict(horizon=horizon)
    h = horizon or cli.horizons[0]

    # Detect output mode (multiclass predict() has no composite_score column)
    _multiclass = "composite_score" not in scores.columns
    _phase_cols = (
        [c for c in scores.columns if not c.endswith("_weight")] if _multiclass else []
    )
    _plot_all_phases = _multiclass and phase is None

    # Identify individual indicator score columns (binary mode only)
    ind_cols = [
        c for c in scores.columns if c.endswith("_score") and c != "composite_score"
    ]

    # Countries to plot
    all_countries = scores.index.get_level_values(0).unique().tolist()
    sel = [c for c in (countries or all_countries) if c in all_countries]
    if not sel:
        raise ValueError("No matching countries found in composite score output.")

    n = len(sel)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    default_w = max(6, ncols * 5)
    default_h = max(4, nrows * 3.5)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize or (default_w, default_h), squeeze=False
    )

    thr = threshold if threshold is not None else RECESSION_THRESHOLD
    palette = list(PALETTE_CATEGORICAL)

    for ax_idx, country in enumerate(sel):
        row, col = divmod(ax_idx, ncols)
        ax = axes[row][col]

        if _multiclass:
            # --- Multiclass: draw all phase probability lines or a single chosen phase ---
            try:
                crow = scores.loc[country]
            except KeyError:
                ax.set_title(country)
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue

            plot_phases = (
                _phase_cols
                if _plot_all_phases
                else (
                    [phase]
                    if phase in _phase_cols
                    else (_phase_cols[:1] if _phase_cols else [])
                )
            )
            if not plot_phases:
                ax.set_title(country)
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue

            years = crow[plot_phases[0]].sort_index().index.astype(int)

            if regimes is not None and country in regimes.index.get_level_values(0):
                creg = regimes.xs(country, level=0).sort_index()
                _shade_phases(ax, creg)

            for ph in plot_phases:
                if ph not in crow.columns:
                    continue
                vals = crow[ph].sort_index()
                ax.plot(
                    vals.index.astype(int),
                    vals.values,
                    color=_PHASE_FILL.get(ph, "grey"),
                    linewidth=2.0,
                    zorder=4,
                    label=ph.title(),
                )

            if not _plot_all_phases:
                ax.axhline(
                    thr,
                    color="black",
                    linewidth=1.0,
                    linestyle=":",
                    alpha=0.7,
                    label=f"Threshold ({thr:.2f})",
                )

            ylabel = "P(phase)" if _plot_all_phases else f"P({plot_phases[0].title()})"

        else:
            # --- Binary: original composite-score logic ---
            try:
                cscore = scores.loc[country]["composite_score"].sort_index()
            except KeyError:
                ax.set_title(country)
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue

            years = cscore.index.astype(int)

            if regimes is not None and country in regimes.index.get_level_values(0):
                creg = regimes.xs(country, level=0).sort_index()
                _shade_phases(ax, creg)

            if show_individual:
                for i, icol in enumerate(ind_cols):
                    if icol not in scores.columns:
                        continue
                    try:
                        iscore = scores.loc[country][icol].sort_index()
                    except KeyError:
                        continue
                    ax.plot(
                        iscore.index.astype(int),
                        iscore.values,
                        color=palette[i % len(palette)],
                        alpha=0.35,
                        linewidth=0.9,
                        linestyle="--",
                    )

            ax.plot(
                years,
                cscore.values,
                color=COLOR_NEGATIVE,
                linewidth=2.0,
                zorder=4,
                label="Composite score",
            )
            ax.axhline(
                thr,
                color="black",
                linewidth=1.0,
                linestyle=":",
                alpha=0.7,
                label=f"Threshold ({thr:.2f})",
            )
            ylabel = "Score"

        ax.set_xlim(int(years.min()), int(years.max()))
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{country}  (h={h}yr)", fontsize=9, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlabel("Year", fontsize=8)
        apply_style(ax)

    # Hide unused axes
    for ax_idx in range(n, nrows * ncols):
        row, col = divmod(ax_idx, ncols)
        axes[row][col].set_visible(False)

    # Legend on first axis
    if sel:
        if _plot_all_phases:
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=_PHASE_FILL.get(ph, "grey"),
                    linewidth=2.0,
                    label=ph.title(),
                )
                for ph in _phase_cols
            ]
        else:
            handles = [
                Line2D(
                    [0], [0], color=COLOR_NEGATIVE, linewidth=2.0, label="Composite"
                ),
                Line2D(
                    [0],
                    [0],
                    color="black",
                    linewidth=1.0,
                    linestyle=":",
                    label=f"Threshold ({thr:.2f})",
                ),
            ]
            if show_individual and ind_cols:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        color="grey",
                        linewidth=0.9,
                        linestyle="--",
                        alpha=0.5,
                        label="Individual indicator",
                    )
                )
        axes[0][0].legend(handles=handles, fontsize=7, loc="upper left", framealpha=0.7)

    if _multiclass and _plot_all_phases:
        suptitle = f"Composite Leading Indicator — Phase Distribution (h={h} yr)"
    elif _multiclass:
        suptitle = f"Composite Leading Indicator — {(phase or _phase_cols[0]).title()} Probability (h={h} yr)"
    else:
        suptitle = f"Composite Leading Indicator — Recession Risk (h={h} yr)"
    fig.suptitle(suptitle, fontsize=11, fontweight="bold", y=1.01)
    add_watermark(fig)
    fig.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _shade_phases(ax, regimes_country: pd.Series) -> None:
    """Fill background bands for each phase regime span on *ax*."""
    if regimes_country.empty:
        return
    years = regimes_country.index.astype(int)
    labels = regimes_country.values
    current_phase = labels[0]
    start_yr = int(years[0])
    for i in range(1, len(years)):
        if labels[i] != current_phase or i == len(years) - 1:
            end_yr = int(years[i])
            color = _PHASE_FILL.get(str(current_phase), "#dddddd")
            ax.axvspan(start_yr - 0.5, end_yr - 0.5, color=color, alpha=0.10, zorder=0)
            current_phase = labels[i]
            start_yr = end_yr
