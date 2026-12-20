"""Basic panel time-series plots: line charts, heatmaps, and regime bands."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import matplotlib.patches as mpatches
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config import IMF_ALL_INDICATORS, TIME_COL
from macropy.config.plots.config_plots_base import (
    FIGURE_SIZE_WIDE,
    PALETTE_CATEGORICAL,
)
from macropy.plots._helpers import _REGIME_COLORS, _get_timeseries
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_indicator_timeseries",
    "plot_group_comparison",
    "plot_heatmap_snapshot",
    "plot_regime_bands",
]


def _plot_index(index: pd.Index) -> pd.Index:
    """Convert pandas periods to timestamps accepted by matplotlib."""
    if isinstance(index, pd.PeriodIndex):
        return index.to_timestamp(how="end")
    return index


def plot_indicator_timeseries(
    panel: pd.DataFrame,
    indicator: str,
    ref_areas: Optional[Sequence[str]] = None,
    ax: Optional[Axes] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    *,
    countries: Optional[Sequence[str]] = None,
) -> Figure:
    """Line chart: one indicator across multiple countries.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    indicator:
        Column name in *panel* to plot.
    ref_areas:
        Countries to include.  ``None`` uses all countries (capped at 10 for
        readability).
    ax:
        Existing axes for subplot embedding.
    title:
        Plot title.  Defaults to *indicator*.
    figsize:
        ``(width, height)`` in inches.
    save_path:
        If given, save the figure to this path.
    show:
        Call ``plt.show()`` when True.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if ref_areas is not None and countries is not None:
        raise ValueError("Pass either ref_areas or countries, not both.")
    selected_countries = countries if countries is not None else ref_areas
    ts = _get_timeseries(panel, indicator)

    if selected_countries is not None:
        cols = [c for c in selected_countries if c in ts.columns]
        ts = ts[cols]
    else:
        ts = ts.iloc[:, :10]  # cap for readability

    fig, ax = make_figure(ax, figsize or FIGURE_SIZE_WIDE)

    for i, country in enumerate(ts.columns):
        color = PALETTE_CATEGORICAL[i % len(PALETTE_CATEGORICAL)]
        ax.plot(
            _plot_index(ts.index),
            ts[country],
            label=country,
            color=color,
            linewidth=1.8,
        )

    ax.set_title(
        title if title is not None else IMF_ALL_INDICATORS.get(indicator, indicator)
    )
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel(indicator)
    ax.legend(fontsize=8, ncol=max(1, len(ts.columns) // 5))
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    logger.debug(
        "plot_indicator_timeseries: %s, %d countries", indicator, len(ts.columns)
    )
    return fig


def plot_group_comparison(
    panel: pd.DataFrame,
    indicator: str,
    groups: Dict[str, Sequence[str]],
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Line chart comparing country-group averages for one indicator.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    indicator:
        Column name to aggregate.
    groups:
        Mapping of ``{group_label: [country_codes]}``.
    ax, figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ts = _get_timeseries(panel, indicator)

    fig, ax = make_figure(ax, figsize or FIGURE_SIZE_WIDE)

    for i, (label, members) in enumerate(groups.items()):
        cols = [c for c in members if c in ts.columns]
        if not cols:
            continue
        avg = ts[cols].mean(axis=1)
        color = PALETTE_CATEGORICAL[i % len(PALETTE_CATEGORICAL)]
        ax.plot(
            _plot_index(avg.index), avg.values, label=label, color=color, linewidth=2
        )

    ax.set_title(f"{IMF_ALL_INDICATORS.get(indicator, indicator)} — group averages")
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel(indicator)
    ax.legend()
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_heatmap_snapshot(
    panel: pd.DataFrame,
    year: int,
    indicators: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Heat-map of z-normalised indicator values for a single year.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    year:
        The TIME_PERIOD year to snapshot.
    indicators:
        Columns to include.  ``None`` uses all numeric columns in the panel.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    all_years = panel.index.get_level_values(TIME_COL).unique()
    if year is None:
        for y in sorted(all_years, reverse=True):
            if panel.xs(y, level=TIME_COL).notna().any(axis=None):
                year = int(y)
                break
        else:
            year = int(sorted(all_years)[-1])
    if year not in all_years:
        raise ValueError(f"Year {year} not in panel (available: {sorted(all_years)})")

    numeric_cols = panel.select_dtypes(include="number").columns.tolist()
    cols = [c for c in (indicators or numeric_cols) if c in numeric_cols]
    snap = panel.xs(year, level=TIME_COL)[cols]

    snap_z = (snap - snap.mean()) / snap.std().replace(0, 1)

    n_countries, n_ind = snap_z.shape
    fig_h = max(4, n_countries * 0.35)
    fig_w = max(6, n_ind * 1.2)
    fig, ax = make_figure(None, figsize or (fig_w, fig_h))

    im = ax.imshow(snap_z.values, aspect="auto", cmap="RdYlGn", vmin=-2.5, vmax=2.5)
    ax.set_xticks(range(n_ind))
    ax.set_xticklabels(snap_z.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_countries))
    ax.set_yticklabels(snap_z.index, fontsize=8)
    ax.set_title(f"IMF Snapshot — {year} (z-scores)")
    fig.colorbar(im, ax=ax, label="z-score")
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    logger.debug("plot_heatmap_snapshot: year=%d, %d×%d", year, n_countries, n_ind)
    return fig


def plot_regime_bands(
    panel: pd.DataFrame,
    country: str,
    indicator: str,
    regimes: pd.Series,
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Time-series with shaded background bands by economic regime.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    country:
        REF_AREA code to plot.
    indicator:
        Column name for the time series line.
    regimes:
        MultiIndex Series ``(REF_AREA, TIME_PERIOD)`` → regime label (from
        :class:`~macropy.analysis.RegimeDetector`).
    ax, figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from macropy.config.plots.config_plots_base import COLOR_NEUTRAL

    ts = _get_timeseries(panel, indicator)
    if country not in ts.columns:
        raise KeyError(f"Country '{country}' not found in panel.")

    series = ts[country].dropna()
    fig, ax = make_figure(ax, figsize or FIGURE_SIZE_WIDE)

    try:
        country_regimes = regimes.xs(country, level=0)
    except KeyError:
        country_regimes = pd.Series(dtype="object")

    for period in series.index:
        label = country_regimes.get(period, "unknown")
        color = _REGIME_COLORS.get(str(label), COLOR_NEUTRAL)
        if isinstance(period, pd.Period):
            start, end = period.start_time, period.end_time
        else:
            start, end = period - 0.5, period + 0.5
        ax.axvspan(start, end, alpha=0.25, color=color, linewidth=0)

    ax.plot(
        _plot_index(series.index), series.values, color="#1d7bbf", linewidth=2, zorder=3
    )

    patches = [
        mpatches.Patch(color=c, alpha=0.5, label=r)
        for r, c in _REGIME_COLORS.items()
        if r != "unknown"
    ]
    ax.legend(handles=patches, fontsize=7, loc="upper left")
    ax.set_title(f"{country} — {indicator} with regime bands")
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel(indicator)
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
