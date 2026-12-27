"""Time-series forecasting plots: ARIMA, VAR, IRF, walk-forward CV, fan charts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from macropy.config import TIME_COL
from macropy.config.plots.config_base import (
    COLOR_NEUTRAL,
    FIGURE_SIZE,
    PALETTE_CATEGORICAL,
)
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_arima_forecast",
    "plot_var_forecast",
    "plot_irf",
    "plot_walk_forward_cv",
    "plot_fan_chart",
]


def plot_arima_forecast(
    arima_model: "ARIMAForecast",  # noqa: F821
    forecasts: pd.DataFrame,
    country: str,
    imf_projections: Optional[pd.DataFrame] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Historical time series + ARIMA forecast for a single country.

    Parameters
    ----------
    arima_model:
        Fitted :class:`~macropy.analysis.modelling.ARIMAForecast`.
        Must expose ``.panel`` and ``.indicator`` attributes.
    forecasts:
        DataFrame returned by ``arima_model.fit_predict()``.
    country:
        ISO-2 country code to plot.
    imf_projections:
        Optional IMF projection panel overlaid as a dotted reference line.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    panel = arima_model.panel
    indicator = arima_model.indicator

    areas = panel.index.get_level_values(0)
    historical = (
        panel.loc[country][indicator].dropna()
        if country in areas
        else pd.Series(dtype=float)
    )

    fc_areas = forecasts.index.get_level_values(0)
    if country in fc_areas:
        fc_row = forecasts.loc[country]
        fc_mean = fc_row["forecast"]
        fc_lower = fc_row["lower_ci"]
        fc_upper = fc_row["upper_ci"]
    else:
        fc_mean = forecasts["forecast"].iloc[:0]
        fc_lower = fc_mean
        fc_upper = fc_mean

    fig, ax = make_figure(None, figsize or (12, 5))
    ax.plot(
        historical.index.astype(int),
        historical.values,
        color=PALETTE_CATEGORICAL[0],
        linewidth=2,
        label="Historical (actual)",
    )
    ax.plot(
        fc_mean.index.astype(int),
        fc_mean.values,
        color=PALETTE_CATEGORICAL[2],
        linewidth=2,
        linestyle="--",
        marker="o",
        label="ARIMA forecast",
    )
    if len(fc_mean) > 0:
        ax.fill_between(
            fc_mean.index.astype(int),
            fc_lower.values,
            fc_upper.values,
            color=PALETTE_CATEGORICAL[2],
            alpha=0.15,
            label="95% CI",
        )

    if imf_projections is not None and len(imf_projections) > 0:
        try:
            proj_areas = imf_projections.index.get_level_values(0)
            if country in proj_areas and indicator in imf_projections.columns:
                imf_proj = imf_projections.loc[country][indicator].dropna()
                if len(imf_proj) > 0:
                    ax.plot(
                        imf_proj.index.astype(int),
                        imf_proj.values,
                        color=COLOR_NEUTRAL,
                        linewidth=1.5,
                        linestyle=":",
                        marker="x",
                        markersize=5,
                        label="IMF projection",
                    )
        except (KeyError, TypeError):
            pass

    ax.axhline(0, color="black", linewidth=0.7, linestyle=":")
    if len(historical) > 0:
        ax.axvline(
            int(historical.index[-1]),
            color=COLOR_NEUTRAL,
            linewidth=0.8,
            linestyle="--",
            alpha=0.6,
        )

    ax.set_title(f"{country} — {indicator}: Actuals + ARIMA Forecast")
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel("%")
    ax.legend()
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_var_forecast(
    vf: "VARForecast",  # noqa: F821
    forecasts: pd.DataFrame,
    country: str,
    indicator: str,
    imf_projections: Optional[pd.DataFrame] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Historical time series + VAR forecast with confidence bands.

    Parameters
    ----------
    vf:
        Fitted :class:`~macropy.analysis.modelling.VARForecast`.
    forecasts:
        DataFrame returned by ``vf.fit_predict()``.
    country:
        REF_AREA code to plot.
    indicator:
        Indicator to plot (must be in ``vf.indicators``).
    imf_projections:
        Optional IMF projection panel overlaid as a dotted reference line.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    panel = vf._panel
    areas = panel.index.get_level_values(0)
    historical = (
        panel.loc[country][indicator].dropna().sort_index()
        if country in areas
        else pd.Series(dtype=float)
    )

    fc_areas = forecasts.index.get_level_values(0) if not forecasts.empty else []
    if country in fc_areas:
        fc_row = forecasts.loc[country]
        fc_mean = fc_row[indicator]
        fc_lower = fc_row.get(f"{indicator}_lower", fc_mean)
        fc_upper = fc_row.get(f"{indicator}_upper", fc_mean)
    else:
        fc_mean = pd.Series(dtype=float)
        fc_lower = fc_mean
        fc_upper = fc_mean

    fig, ax = make_figure(None, figsize or (12, 5))
    ax.plot(
        historical.index.astype(int),
        historical.values,
        color=PALETTE_CATEGORICAL[0],
        linewidth=2,
        label="Historical (actual)",
    )
    if len(fc_mean) > 0:
        ax.plot(
            fc_mean.index.astype(int),
            fc_mean.values,
            color=PALETTE_CATEGORICAL[1],
            linewidth=2,
            linestyle="--",
            marker="o",
            label="VAR forecast",
        )
        ax.fill_between(
            fc_mean.index.astype(int),
            fc_lower.values,
            fc_upper.values,
            color=PALETTE_CATEGORICAL[1],
            alpha=0.15,
            label="95% CI",
        )

    if imf_projections is not None and len(imf_projections) > 0:
        try:
            proj_areas = imf_projections.index.get_level_values(0)
            if country in proj_areas and indicator in imf_projections.columns:
                imf_proj = imf_projections.loc[country][indicator].dropna()
                if len(imf_proj) > 0:
                    ax.plot(
                        imf_proj.index.astype(int),
                        imf_proj.values,
                        color=COLOR_NEUTRAL,
                        linewidth=1.5,
                        linestyle=":",
                        marker="x",
                        markersize=5,
                        label="IMF projection",
                    )
        except (KeyError, TypeError):
            pass

    ax.axhline(0, color="black", linewidth=0.7, linestyle=":")
    if len(historical) > 0:
        ax.axvline(
            int(historical.index[-1]),
            color=COLOR_NEUTRAL,
            linewidth=0.8,
            linestyle="--",
            alpha=0.6,
        )
    ax.set_title(
        f"{country} — {indicator}: Actuals + VAR({vf._selected_lags.get(country, '?')}) Forecast"
    )
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel(indicator)
    ax.legend()
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_irf(
    irf_result: "IRFResult",  # noqa: F821
    indicators: Optional[Sequence[str]] = None,
    orth: bool = True,
    title: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Grid of impulse-response charts from a :class:`IRFResult`.

    Parameters
    ----------
    irf_result:
        :class:`~macropy.analysis.modelling.IRFResult` returned by
        :meth:`VARForecast.irf`.
    indicators:
        Ordered list of variable names.  Defaults to the names stored in
        *irf_result*.
    orth:
        Plot orthogonalised (Cholesky) IRFs (default ``True``).
    title:
        Overall ``suptitle`` for the grid.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from macropy.config.plots.config_base import PALETTE_CATEGORICAL as _PAL

    names = indicators or irf_result._names
    n = len(names)
    arr = irf_result._irf.orth_irfs if orth else irf_result._irf.irfs
    periods = arr.shape[0]
    x = np.arange(periods)

    fig, axes = plt.subplots(
        n,
        n,
        figsize=figsize or (max(4, n * 3.5), max(4, n * 2.8)),
        sharex=True,
    )
    if n == 1:
        axes = np.array([[axes]])
    elif axes.ndim == 1:
        axes = axes.reshape(n, n)

    for row, resp in enumerate(names):
        resp_idx = names.index(resp)
        for col, imp in enumerate(names):
            imp_idx = names.index(imp)
            ax = axes[row][col]
            vals = arr[:, resp_idx, imp_idx]
            color = _PAL[col % len(_PAL)]
            ax.plot(x, vals, color=color, linewidth=1.8)
            ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
            ax.fill_between(x, 0, vals, alpha=0.10, color=color)
            if row == 0:
                ax.set_title(f"Shock: {imp}", fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{resp}", fontsize=9, fontweight="bold")
            apply_style(ax)

    kind = "Orthogonalised" if orth else "Reduced-form"
    fig.suptitle(title or f"{kind} Impulse Response Functions", y=1.02, fontsize=11)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_walk_forward_cv(
    result: "WalkForwardResult",  # noqa: F821
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Two-panel diagnostic chart for a :class:`WalkForwardResult`.

    Parameters
    ----------
    result:
        :class:`~macropy.analysis.modelling.WalkForwardResult` returned by
        :meth:`WalkForwardCV.run`.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    preds = result.oos_predictions.dropna(subset=["y_true", "y_pred"])
    metrics = result.metrics.dropna(subset=["rmse", "mae"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize or (13, 5))

    lim_lo = min(preds["y_true"].min(), preds["y_pred"].min()) * 1.1
    lim_hi = max(preds["y_true"].max(), preds["y_pred"].max()) * 1.1
    ax1.scatter(
        preds["y_true"],
        preds["y_pred"],
        alpha=0.55,
        s=22,
        color=PALETTE_CATEGORICAL[0],
        zorder=3,
    )
    ref = [min(lim_lo, lim_hi), max(lim_lo, lim_hi)]
    ax1.plot(ref, ref, color="black", linewidth=0.9, linestyle="--", label="y = x")
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title(f"OOS Predictions  (N={len(preds)})")
    ax1.legend(fontsize=8)
    apply_style(ax1)

    folds = metrics["fold"].astype(int).values
    width = 0.35
    ax2.bar(
        folds - width / 2,
        metrics["rmse"].values,
        width=width,
        color=PALETTE_CATEGORICAL[0],
        alpha=0.75,
        label="RMSE",
    )
    ax2.bar(
        folds + width / 2,
        metrics["mae"].values,
        width=width,
        color=PALETTE_CATEGORICAL[2],
        alpha=0.75,
        label="MAE",
    )

    mean_metrics = result.mean_metrics
    ax2.axhline(
        mean_metrics.get("rmse", 0),
        color=PALETTE_CATEGORICAL[0],
        linewidth=1.2,
        linestyle=":",
        label=f"mean RMSE={mean_metrics.get('rmse', 0):.3f}",
    )
    ax2.axhline(
        mean_metrics.get("mae", 0),
        color=PALETTE_CATEGORICAL[2],
        linewidth=1.2,
        linestyle="-.",
        label=f"mean MAE={mean_metrics.get('mae', 0):.3f}",
    )
    ax2.set_xlabel("Fold")
    ax2.set_ylabel("Error")
    ax2.set_title("Per-fold RMSE & MAE")
    ax2.legend(fontsize=8)
    apply_style(ax2)

    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_fan_chart(
    fan_data: pd.DataFrame,
    country: str,
    indicator: str,
    historical: Optional[pd.Series] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Generic fan chart for BVAR or GaR percentile bands.

    Parameters
    ----------
    fan_data:
        DataFrame with columns ``mean``, ``p10``, ``p25``, ``p75``, ``p90``
        (as returned by :meth:`BVARForecast.fan_chart` or :meth:`GrowthAtRisk.fan_chart_data`).
    country:
        REF_AREA code for the chart title.
    indicator:
        Indicator name for the y-axis label.
    historical:
        Optional historical series to plot before the forecast horizon.
    title:
        Override the auto-generated title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    expected = {"mean", "p10", "p25", "p75", "p90"}
    if not expected.issubset(fan_data.columns):
        raise KeyError(f"fan_data must contain: {expected}")

    years = fan_data.index.astype(int)
    fig, ax = make_figure(None, figsize or FIGURE_SIZE)

    ax.fill_between(
        years,
        fan_data["p10"],
        fan_data["p90"],
        alpha=0.15,
        color=PALETTE_CATEGORICAL[2],
        label="10–90 %",
    )
    ax.fill_between(
        years,
        fan_data["p25"],
        fan_data["p75"],
        alpha=0.30,
        color=PALETTE_CATEGORICAL[2],
        label="25–75 %",
    )
    ax.plot(
        years,
        fan_data["mean"],
        color=PALETTE_CATEGORICAL[2],
        linewidth=1.8,
        label="Posterior mean",
    )

    if historical is not None:
        hist_years = historical.index.astype(int)
        ax.plot(
            hist_years,
            historical.values,
            color="black",
            linewidth=1.2,
            linestyle="-",
            label="Historical",
        )

    ax.axvline(years[0] - 0.5, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Year")
    ax.set_ylabel(indicator)
    ax.set_title(title or f"BVAR Fan Chart — {country}: {indicator}")
    ax.legend(fontsize=8)
    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
