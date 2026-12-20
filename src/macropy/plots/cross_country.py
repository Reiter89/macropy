"""Cross-country comparison plots: World Bank indicators, KPI tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
from matplotlib.figure import Figure

from macropy.config.plots.config_plots_base import (
    COLOR_NEGATIVE,
    COLOR_POSITIVE,
    FIGURE_SIZE,
)
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_world_bank_comparison",
]


def plot_world_bank_comparison(
    panel: pd.DataFrame,
    indicator: str,
    countries: Optional[List[str]] = None,
    max_countries: int = 10,
    latest_year: Optional[int] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Horizontal bar chart comparing a WDI indicator across countries.

    Parameters
    ----------
    panel:
        MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel containing *indicator*.
    indicator:
        Column name to visualise.
    countries:
        Subset of REF_AREA codes.  ``None`` = all.
    max_countries:
        Cap on number of bars (top by absolute value).  Default 10.
    latest_year:
        Year snapshot to use.  ``None`` = most recent non-NaN year.
    title:
        Custom figure title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if indicator not in panel.columns:
        raise KeyError(f"Indicator '{indicator}' not found in panel.")

    data = panel[indicator].dropna()
    if countries:
        data = data[data.index.get_level_values(0).isin(countries)]

    if latest_year is not None:
        snap = (
            data.xs(latest_year, level=1)
            if latest_year in data.index.get_level_values(1)
            else data.groupby(level=0).last()
        )
        year_label = str(latest_year)
    else:
        snap = data.groupby(level=0).last()
        year_label = "latest"

    snap = snap.dropna().sort_values(ascending=True)
    if len(snap) > max_countries:
        snap = snap.nlargest(max_countries).sort_values(ascending=True)

    colors = [COLOR_POSITIVE if v >= 0 else COLOR_NEGATIVE for v in snap.values]

    fig, ax = make_figure(None, figsize or FIGURE_SIZE)
    y_pos = range(len(snap))
    ax.barh(
        list(y_pos),
        snap.values.astype(float),
        color=colors,
        edgecolor="white",
        height=0.6,
    )
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(snap.index.tolist(), fontsize=8)
    ax.set_xlabel(indicator)
    ax.set_title(title or f"{indicator} by Country ({year_label})")
    ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")

    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
