"""Plots for canonical forecast predictions and comparison metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config.plots.config_plots_base import FIGURE_SIZE, FIGURE_SIZE_WIDE
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

__all__ = ["plot_forecast_metrics", "plot_prediction_accuracy"]


def plot_forecast_metrics(
    scores: pd.DataFrame,
    *,
    metric: str = "RMSE",
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Plot a country-by-model metric table as grouped bars."""
    if metric not in scores:
        raise ValueError(f"Metric '{metric}' is not present in scores.")
    if not isinstance(scores.index, pd.MultiIndex) or scores.index.nlevels != 2:
        raise ValueError("Scores must use a two-level (country, model) index.")
    values = scores[metric].unstack(level=1)
    fig, axis = make_figure(ax, figsize or FIGURE_SIZE_WIDE)
    values.plot.bar(ax=axis, width=0.8)
    axis.set_title(title or f"Out-of-Sample Forecast {metric}")
    axis.set_xlabel("Country")
    axis.set_ylabel(metric)
    axis.legend(title="Model", frameon=False)
    apply_style(axis)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_prediction_accuracy(
    predictions: pd.DataFrame,
    *,
    ax: Optional[Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = "Out-of-Sample Actual vs Predicted Growth",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Scatter canonical predictions against realised values by dataset."""
    required = ["dataset", "actual", "prediction"]
    missing = [column for column in required if column not in predictions]
    if missing:
        raise ValueError(f"Predictions are missing columns: {missing}")
    fig, axis = make_figure(ax, figsize or FIGURE_SIZE)
    for dataset, group in predictions.groupby("dataset"):
        axis.scatter(group["actual"], group["prediction"], alpha=0.65, label=dataset)
    lower = min(predictions["actual"].min(), predictions["prediction"].min())
    upper = max(predictions["actual"].max(), predictions["prediction"].max())
    axis.plot(
        [lower, upper], [lower, upper], color="#333333", linestyle="--", linewidth=1
    )
    axis.set_title(title)
    axis.set_xlabel("Actual")
    axis.set_ylabel("Prediction")
    axis.legend(title="Model", frameon=False)
    apply_style(axis)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
