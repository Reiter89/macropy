"""plot_phase_forecast — historical regime bands extended into forecast horizon.

Shows a single country's indicator time series with:
* Solid colour bands for historical regime classification.
* Hatched, lower-opacity bands for the forecast-horizon regime predictions.
* Optional CI shading (from fan-chart-style forecasters such as BVAR).

Example
-------
>>> from macropy.analysis.economic.regime import RegimeDetector
>>> from macropy.analysis.economic.phase_forecast import PhaseForecast
>>> from macropy.plots.economic.phase_forecast import plot_phase_forecast
>>>
>>> detector = RegimeDetector(actuals_panel)
>>> pf = PhaseForecast(actuals_panel, vf.fit_predict(), detector)
>>> labels = pf.classify()
>>> historical_regimes = detector.detect_multivariate()
>>> fig = plot_phase_forecast(
...     historical_regimes=historical_regimes,
...     forecast_labels=labels,
...     panel=actuals_panel,
...     forecast_panel=pf.point_forecast,
...     country="US",
...     indicator="NGDP_RPCH",
...     show=True,
... )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib.patches as mpatches
import pandas as pd
from matplotlib.figure import Figure

from macropy.config.plots.config_base import (
    COLOR_NEUTRAL,
    FIGURE_SIZE_WIDE,
)
from macropy.plots._helpers import _REGIME_COLORS
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = ["plot_phase_forecast"]

# Hatching style for the forecast horizon bands.
_FORECAST_HATCH = "////"

# Extended colour map: adds multivariate-only phases not in the original dict.
_EXTENDED_REGIME_COLORS: dict[str, str] = {
    **_REGIME_COLORS,
    "overheating": "#f39c12",
    "stagflation": "#e74c3c",
    "deflation": "#5dade2",
}


def plot_phase_forecast(
    historical_regimes: pd.Series,
    forecast_labels: pd.DataFrame,
    panel: pd.DataFrame,
    country: str,
    indicator: str,
    forecast_panel: Optional[pd.DataFrame] = None,
    ci_lower_col: Optional[str] = None,
    ci_upper_col: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Timeline chart: historical regime bands + forecast phase bands.

    Parameters
    ----------
    historical_regimes:
        MultiIndex Series ``(REF_AREA, TIME_PERIOD)`` → regime label.
        Output of ``RegimeDetector.detect_multivariate()`` on the actuals.
    forecast_labels:
        Output of ``PhaseForecast.classify()`` — MultiIndex DataFrame with
        column ``phase_label``.
    panel:
        Historical actuals panel (MultiIndex ``(REF_AREA, TIME_PERIOD)``).
        Used to extract the indicator time series.
    country:
        REF_AREA code to plot.
    indicator:
        Column in *panel* to draw as the main time series line.
    forecast_panel:
        Point-forecast panel (same schema as *panel*).  When provided, the
        forecast indicator values are drawn as a dashed line extending the
        historical series.
    ci_lower_col / ci_upper_col:
        Column names in *forecast_panel* for the lower/upper confidence
        bounds.  When both are given, a shaded CI band is drawn over the
        forecast period.
    figsize, title, save_path, show:
        Standard output kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # ---- Extract historical series ----
    if country not in panel.index.get_level_values(0):
        raise KeyError(f"Country '{country}' not found in panel.")
    hist_series = panel.loc[country, indicator].sort_index().dropna()

    # ---- Extract forecast series ----
    fc_series: Optional[pd.Series] = None
    fc_lower: Optional[pd.Series] = None
    fc_upper: Optional[pd.Series] = None
    if forecast_panel is not None and country in forecast_panel.index.get_level_values(
        0
    ):
        fc_df = forecast_panel.loc[country].sort_index()
        if indicator in fc_df.columns:
            fc_series = fc_df[indicator].dropna()
        if ci_lower_col and ci_lower_col in fc_df.columns:
            fc_lower = fc_df[ci_lower_col]
        if ci_upper_col and ci_upper_col in fc_df.columns:
            fc_upper = fc_df[ci_upper_col]

    # ---- Regime helpers ----
    def _get_regimes(regimes_series: pd.Series) -> pd.Series:
        try:
            return regimes_series.xs(country, level=0)
        except KeyError:
            return pd.Series(dtype="object")

    hist_reg = _get_regimes(historical_regimes)

    fc_reg: pd.Series = pd.Series(dtype="object")
    if "phase_label" in forecast_labels.columns:
        fc_reg_raw = forecast_labels["phase_label"]
        fc_reg = _get_regimes(fc_reg_raw)

    # ---- Build figure ----
    fig, ax = make_figure(None, figsize or FIGURE_SIZE_WIDE)

    # Historical regime band shading
    for yr in hist_series.index:
        label = hist_reg.get(yr, "unknown")
        color = _EXTENDED_REGIME_COLORS.get(str(label), COLOR_NEUTRAL)
        ax.axvspan(yr - 0.5, yr + 0.5, alpha=0.25, color=color, linewidth=0, zorder=1)

    # Forecast regime band shading (hatched)
    if fc_series is not None:
        for yr in fc_series.index:
            label = str(fc_reg.get(yr, "unknown"))
            color = _EXTENDED_REGIME_COLORS.get(label, COLOR_NEUTRAL)
            ax.axvspan(
                yr - 0.5,
                yr + 0.5,
                alpha=0.15,
                color=color,
                linewidth=0,
                hatch=_FORECAST_HATCH,
                edgecolor=color,
                zorder=1,
            )

    # CI band over forecast
    if fc_series is not None and fc_lower is not None and fc_upper is not None:
        ax.fill_between(
            fc_series.index,
            fc_lower.reindex(fc_series.index),
            fc_upper.reindex(fc_series.index),
            alpha=0.15,
            color="#1d7bbf",
            zorder=2,
        )

    # Historical line
    ax.plot(
        hist_series.index,
        hist_series.values,
        color="#1d7bbf",
        linewidth=2,
        zorder=3,
        label="Historical",
    )

    # Forecast line (dashed)
    if fc_series is not None:
        # Connect last historical to first forecast point
        if not hist_series.empty:
            connect_x = [hist_series.index[-1], fc_series.index[0]]
            connect_y = [hist_series.iloc[-1], fc_series.iloc[0]]
            ax.plot(
                connect_x,
                connect_y,
                color="#1d7bbf",
                linewidth=2,
                linestyle="--",
                zorder=3,
            )
        ax.plot(
            fc_series.index,
            fc_series.values,
            color="#1d7bbf",
            linewidth=2,
            linestyle="--",
            zorder=3,
            label="Forecast",
        )

    # Vertical divider at forecast start
    if fc_series is not None and not fc_series.empty:
        ax.axvline(
            fc_series.index[0] - 0.5,
            color="#888888",
            linewidth=1.0,
            linestyle=":",
            zorder=4,
        )

    # Legend: regime colours
    legend_items = [
        mpatches.Patch(color=c, alpha=0.5, label=r)
        for r, c in _EXTENDED_REGIME_COLORS.items()
        if r != "unknown"
    ]
    ax.legend(
        handles=legend_items, fontsize=7, loc="upper left", ncol=3, framealpha=0.7
    )

    title = title or f"{country} — {indicator}: Historical Regimes & Phase Forecast"
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel(indicator)
    apply_style(ax)
    add_watermark(fig)
    fig.tight_layout()
    save_or_show(fig, save_path, show)
    return fig
