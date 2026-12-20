"""Convergence and gap analysis plots: σ-convergence, β-convergence, gap charts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config import TIME_COL
from macropy.config.plots.config_plots_base import (
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_POSITIVE,
    FIGURE_SIZE,
    PALETTE_CATEGORICAL,
)
from macropy.plots._helpers import _get_timeseries
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_sigma_convergence",
    "plot_beta_convergence",
    "plot_gap_analysis",
]


def plot_sigma_convergence(
    panel: pd.DataFrame,
    indicator: str,
    group: Optional[Sequence[str]] = None,
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Cross-sectional σ-convergence chart over time.

    Plots the cross-country standard deviation of *indicator* per year.  A
    declining trend indicates σ-convergence (countries becoming more similar).

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    indicator:
        Column to measure dispersion on.
    group:
        Subset of REF_AREA codes.  ``None`` uses all countries.
    ax, figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ts = _get_timeseries(panel, indicator)
    if group is not None:
        cols = [c for c in group if c in ts.columns]
        ts = ts[cols]

    std_series = ts.std(axis=1).dropna()
    fig, ax = make_figure(ax, figsize or FIGURE_SIZE)
    ax.plot(
        std_series.index, std_series.values, color=PALETTE_CATEGORICAL[0], linewidth=2
    )
    ax.fill_between(
        std_series.index, std_series.values, alpha=0.15, color=PALETTE_CATEGORICAL[0]
    )
    ax.set_title(f"σ-Convergence — {indicator}")
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel("Cross-sectional std dev")
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_beta_convergence(
    panel: pd.DataFrame,
    indicator: str,
    group: Optional[Sequence[str]] = None,
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """β-convergence scatter: initial level vs subsequent growth.

    Tests the *absolute β-convergence* hypothesis: countries with a lower
    initial value of *indicator* in the first available year should grow
    faster on average.  A negative OLS slope confirms β-convergence.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    indicator:
        Column to test convergence on.
    group:
        Subset of REF_AREA codes.  ``None`` uses all countries in the panel.
    ax, figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ts = _get_timeseries(panel, indicator)
    if group is not None:
        cols = [c for c in group if c in ts.columns]
        ts = ts[cols]
    ts = ts.dropna(how="all")
    if ts.empty or ts.shape[0] < 2:
        fig, ax = make_figure(ax, figsize or FIGURE_SIZE)
        ax.set_title(f"β-Convergence — {indicator} (insufficient data)")
        apply_style(ax)
        add_watermark(fig)
        save_or_show(fig, save_path, show)
        return fig

    initial = ts.apply(
        lambda col: col.dropna().iloc[0] if col.dropna().shape[0] > 0 else np.nan
    )

    def _avg_growth(col: pd.Series) -> float:
        valid = col.dropna()
        if len(valid) < 2:
            return np.nan
        return (valid.iloc[-1] - valid.iloc[0]) / (len(valid) - 1)

    growth = ts.apply(_avg_growth)
    df = pd.DataFrame({"initial": initial, "growth": growth}).dropna()

    fig, ax = make_figure(ax, figsize or FIGURE_SIZE)
    ax.scatter(
        df["initial"],
        df["growth"],
        color=PALETTE_CATEGORICAL[0],
        s=60,
        zorder=3,
    )
    for country, row in df.iterrows():
        ax.annotate(
            str(country),
            (row["initial"], row["growth"]),
            fontsize=7,
            ha="left",
            va="bottom",
            xytext=(3, 3),
            textcoords="offset points",
        )

    if len(df) >= 3:
        x = df["initial"].values
        y = df["growth"].values
        m, b = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            x_line,
            m * x_line + b,
            color=COLOR_NEUTRAL,
            linewidth=1.5,
            linestyle="--",
            label=f"OLS slope = {m:.3f}",
        )
        ax.legend(fontsize=9)

    ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_title(f"β-Convergence — {indicator}")
    ax.set_xlabel(f"Initial level ({indicator})")
    ax.set_ylabel("Avg annual change (pp/year)")
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_gap_analysis(
    ca: "ComparativeAnalysis",  # noqa: F821
    country: str,
    group: str,
    indicator: str,
    label: Optional[str] = None,
    benchmark: str = "median",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Two-panel gap chart: country vs group benchmark + gap bar chart.

    Parameters
    ----------
    ca:
        Fitted :class:`~macropy.analysis.ComparativeAnalysis`.
    country:
        ISO-2 country code.
    group:
        Named group (e.g. ``"EU_CORE"``) passed to ``ca.gap()``.
    indicator:
        IMF concept code (e.g. ``"NGDP_RPCH"``).
    label:
        Human-readable axis/title label.  Defaults to *indicator*.
    benchmark:
        ``"mean"`` or ``"median"`` (default).
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    gap = ca.gap(country=country, group=group, indicator=indicator, benchmark=benchmark)
    label = label or indicator

    fig, axes = plt.subplots(1, 2, figsize=figsize or (14, 4))

    axes[0].plot(
        gap.index,
        gap["country"],
        label=country,
        linewidth=2,
        color=PALETTE_CATEGORICAL[0],
    )
    axes[0].plot(
        gap.index,
        gap["group_benchmark"],
        label=f"{group} {benchmark}",
        linestyle="--",
        linewidth=1.5,
        color=PALETTE_CATEGORICAL[1],
    )
    axes[0].set_title(f"{label} — {country} vs {group}")
    axes[0].legend()
    apply_style(axes[0])

    bar_colors = [COLOR_POSITIVE if v >= 0 else COLOR_NEGATIVE for v in gap["gap"]]
    axes[1].bar(gap.index, gap["gap"], color=bar_colors)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"Gap ({country} − {group} {benchmark})")
    apply_style(axes[1])

    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
