"""Plots for integrated annual/quarterly economic outlook results."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config.plots.config_plots_base import (
    FIGURE_SIZE_WIDE,
    PALETTE_CATEGORICAL,
)
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

__all__ = ["plot_outlook_growth", "plot_risk_dashboard"]


def plot_outlook_growth(
    snapshot: pd.DataFrame,
    *,
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = "Annual Baseline vs Latest Quarterly Real Growth",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Compare annual structural and latest quarterly real-GDP growth."""
    required = ["annual_growth", "quarterly_growth"]
    missing = [column for column in required if column not in snapshot]
    if missing:
        raise ValueError(f"Outlook snapshot is missing columns: {missing}")
    values = snapshot[required].dropna(how="all")
    fig, axis = make_figure(ax, figsize or FIGURE_SIZE_WIDE)
    values.plot.bar(
        ax=axis,
        color=PALETTE_CATEGORICAL[:2],
        width=0.78,
    )
    axis.axhline(0, color="#333333", linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel("Country")
    axis.set_ylabel("Real GDP growth (%)")
    axis.legend(["Annual WEO", "Latest quarterly YoY"], frameon=False)
    apply_style(axis)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_risk_dashboard(
    risks: pd.DataFrame,
    *,
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = "Structural and Financial Risk Signals (Column Z-Scores)",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Plot a cross-country heatmap after column-wise standardisation."""
    numeric = risks.select_dtypes(include="number").copy()
    if numeric.empty:
        raise ValueError("Risk dashboard contains no numeric columns.")
    scale = numeric.std(axis=0).replace(0, np.nan)
    zscores = numeric.subtract(numeric.mean(axis=0)).divide(scale).fillna(0.0)
    fig, axis = make_figure(ax, figsize or FIGURE_SIZE_WIDE)
    image = axis.imshow(
        zscores.to_numpy(), aspect="auto", cmap="RdYlGn_r", vmin=-2, vmax=2
    )
    axis.set_xticks(
        range(len(zscores.columns)), labels=zscores.columns, rotation=35, ha="right"
    )
    axis.set_yticks(range(len(zscores.index)), labels=zscores.index)
    axis.set_title(title)
    axis.set_xlabel("Signal")
    axis.set_ylabel("Country")
    fig.colorbar(image, ax=axis, label="Within-signal z-score")
    apply_style(axis)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
