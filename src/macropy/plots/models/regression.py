"""Panel regression, PMG, GMM, cointegration, and VECM plots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from macropy.config.plots.config_base import (
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_POSITIVE,
    FIGURE_SIZE,
    PALETTE_CATEGORICAL,
)
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_panelreg_coefs",
    "plot_pmg_summary",
    "plot_gmm_summary",
    "plot_johansen_test",
    "plot_coint_test",
    "plot_vecm_forecast",
]


def plot_panelreg_coefs(
    result: "PanelRegResult",  # noqa: F821
    title: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Coefficient confidence-interval bar chart for a panel regression result.

    Parameters
    ----------
    result:
        Result object returned by :meth:`~macropy.analysis.modelling.PanelReg.fit`.
    title:
        Figure title.  Defaults to a generic label.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    tbl = result.coefficients()
    coefs = tbl["coef"]
    half_ci = 1.96 * tbl["std_err"]

    fig, ax = make_figure(ax, figsize or (8, 4))
    y_pos = list(range(len(coefs)))
    ax.barh(
        y_pos,
        coefs.values,
        xerr=[half_ci.values, half_ci.values],
        color=PALETTE_CATEGORICAL[0],
        alpha=0.75,
        height=0.5,
        capsize=4,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(coefs.index))
    ax.set_title(title or "Panel Regression Coefficients (95% CI)")
    ax.set_xlabel("Coefficient")
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_pmg_summary(
    result: "PMGResult",  # noqa: F821
    title: str = "PMG Estimation — Long-Run Coefficients",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Long-run coefficient chart + Hausman test annotation.

    Parameters
    ----------
    result:
        :class:`~macropy.analysis.modelling.PMGResult` from
        :meth:`PMGModel.fit`.
    title:
        Figure title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    lr_df = result.long_run_coefficients()
    hausman = result.hausman_test()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize or (13, 5))

    y_pos = range(len(lr_df))
    ax1.errorbar(
        lr_df["coef"].values,
        list(y_pos),
        xerr=1.96 * lr_df["std_err"].values,
        fmt="o",
        color=PALETTE_CATEGORICAL[0],
        ecolor=PALETTE_CATEGORICAL[1],
        capsize=4,
        markersize=7,
        linewidth=1.2,
        label="Coef ± 1.96 SE",
    )
    ax1.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(lr_df.index.tolist(), fontsize=9)
    ax1.set_xlabel("Coefficient")
    ax1.set_title(f"{result.estimator.upper()} Long-Run Coefficients")
    ax1.legend(fontsize=8)
    apply_style(ax1)

    ax2.axis("off")
    rows_text = [
        ["Hausman Test", ""],
        [
            "H statistic",
            (
                f"{hausman.get('statistic', 'N/A'):.4f}"
                if isinstance(hausman.get("statistic"), float)
                else "N/A"
            ),
        ],
        [
            "p-value",
            (
                f"{hausman.get('p_value', 'N/A'):.4f}"
                if isinstance(hausman.get("p_value"), float)
                else "N/A"
            ),
        ],
        ["df", str(hausman.get("df", "N/A"))],
        ["Conclusion", str(hausman.get("conclusion", "N/A"))],
        ["", ""],
        ["N countries", str(result.n_countries)],
        ["N obs total", str(result.n_obs_total)],
    ]
    col_widths = [0.55, 0.45]
    table = ax2.table(
        cellText=rows_text,
        loc="center",
        cellLoc="left",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)
    ax2.set_title("Specification Test")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_gmm_summary(
    result,
    title: str = "Dynamic Panel GMM — Coefficient Plot",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Dot-plot of GMM coefficients with 95 % confidence bands.

    Parameters
    ----------
    result:
        :class:`~macropy.analysis.modelling.supervised.gmm.GMMResult`
        returned by :meth:`GMMPanel.fit`.
    title:
        Figure title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    coefs = result.coefficients
    se = result.std_errors
    names = list(coefs.index)
    vals = coefs.values.astype(float)
    errs = (1.96 * se).values.astype(float)

    fig, ax = make_figure(None, figsize or FIGURE_SIZE)
    y_pos = range(len(names))

    for i, (v, e) in enumerate(zip(vals, errs)):
        color = COLOR_POSITIVE if v > 0 else COLOR_NEGATIVE
        ax.errorbar(v, i, xerr=e, fmt="o", color=color, capsize=4, linewidth=1.2)

    ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Coefficient (±1.96 SE)")
    ax.set_title(title)

    sargan = result.sargan_test()
    ar = result.ar_test()
    info_lines = [
        f"N={result.n_obs} | Groups={result.n_groups} | {result.estimator.title()} GMM",
        (
            f"Sargan p={sargan.get('p_value', 'n/a'):.3f}"
            if isinstance(sargan.get("p_value"), float)
            else ""
        ),
        (
            f"AR(2) p={ar.get('ar2_pval', 'n/a'):.3f}"
            if isinstance(ar.get("ar2_pval"), float)
            else ""
        ),
    ]
    info_text = " | ".join(s for s in info_lines if s)
    ax.text(0.02, -0.07, info_text, transform=ax.transAxes, fontsize=7, color="grey")

    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_johansen_test(
    johansen_result: pd.DataFrame,
    country: str = "",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Bar chart of Johansen trace statistics vs 5 % critical values.

    Parameters
    ----------
    johansen_result:
        DataFrame returned by :meth:`VECMForecast.johansen_test`.
        Expected index: ``rank_hypothesis``.
        Expected columns: ``trace_stat``, ``crit_5pct``, ``reject_H0``,
        ``rank_selected``.
    country:
        REF_AREA code used for the chart title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ranks = johansen_result.index.tolist()
    trace = johansen_result["trace_stat"].tolist()
    crit = johansen_result["crit_5pct"].tolist()
    reject = (
        johansen_result["reject_H0"].tolist()
        if "reject_H0" in johansen_result.columns
        else [False] * len(ranks)
    )
    rank_sel = (
        johansen_result["rank_selected"].iloc[0]
        if "rank_selected" in johansen_result.columns
        else None
    )

    x = np.arange(len(ranks))
    bar_w = 0.38
    fig, ax = make_figure(None, figsize or FIGURE_SIZE)

    colors = [COLOR_POSITIVE if r else COLOR_NEUTRAL for r in reject]
    ax.bar(
        x - bar_w / 2, trace, bar_w, color=colors, alpha=0.85, label="Trace statistic"
    )
    ax.bar(
        x + bar_w / 2,
        crit,
        bar_w,
        color="steelblue",
        alpha=0.50,
        label="Critical value (5 %)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"r ≤ {r}" for r in ranks])
    ax.set_xlabel("Rank hypothesis")
    ax.set_ylabel("Test statistic")
    title = f"Johansen Trace Test — {country}" if country else "Johansen Trace Test"
    if rank_sel is not None:
        title += f"  |  selected rank: {rank_sel}"
    ax.set_title(title)
    ax.legend(fontsize=8)
    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_coint_test(
    results_df: pd.DataFrame,
    title: str = "Panel Cointegration Test Statistics",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Horizontal bar chart of panel cointegration test statistics.

    Parameters
    ----------
    results_df:
        DataFrame returned by :meth:`PanelReg.panel_coint_test`.
        Expected columns: ``test``, ``statistic``, ``p_value``, ``conclusion``.
    title:
        Figure title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if "test" not in results_df.columns or "statistic" not in results_df.columns:
        raise ValueError("results_df must have 'test' and 'statistic' columns.")

    from matplotlib.patches import Patch  # noqa: PLC0415

    tests = results_df["test"].tolist()
    stats = results_df["statistic"].astype(float).tolist()
    p_vals = (
        results_df["p_value"].astype(float).tolist()
        if "p_value" in results_df.columns
        else [None] * len(tests)
    )

    fig, ax = make_figure(None, figsize or FIGURE_SIZE)
    y_pos = range(len(tests))
    colors = [
        COLOR_POSITIVE if p is not None and p < 0.05 else COLOR_NEUTRAL for p in p_vals
    ]

    ax.barh(list(y_pos), stats, color=colors, edgecolor="white", height=0.5)
    ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(tests, fontsize=8)
    ax.set_xlabel("Test statistic (normalised)")
    ax.set_title(title)

    for i, (s, p) in enumerate(zip(stats, p_vals)):
        if p is not None and not np.isnan(p):
            ax.text(
                s + 0.02 * abs(max(stats, default=1) or 1),
                i,
                f"p={p:.3f}",
                va="center",
                fontsize=7,
            )

    legend_elems = [
        Patch(facecolor=COLOR_POSITIVE, label="p < 0.05 (reject H₀: no coint.)"),
        Patch(facecolor=COLOR_NEUTRAL, label="p ≥ 0.05 (fail to reject)"),
    ]
    ax.legend(handles=legend_elems, fontsize=7, loc="lower right")

    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_vecm_forecast(
    forecasts: pd.DataFrame,
    country: str,
    indicator: str,
    historical: Optional[pd.Series] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Historical series + VECM point forecast for one country/indicator.

    Parameters
    ----------
    forecasts:
        MultiIndex ``(REF_AREA, TIME_PERIOD)`` DataFrame as returned by
        :meth:`VECMForecast.fit_predict`.
    country:
        REF_AREA code.
    indicator:
        Column to plot.
    historical:
        Optional historical series to plot before the forecast.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if country not in forecasts.index.get_level_values(0):
        raise KeyError(f"Country '{country}' not found in forecasts.")
    if indicator not in forecasts.columns:
        raise KeyError(f"Indicator '{indicator}' not found in forecasts.")

    fc_ts = forecasts.loc[country][indicator].sort_index()
    fc_years = fc_ts.index.astype(int)

    fig, ax = make_figure(None, figsize or FIGURE_SIZE)

    if historical is not None:
        hist_years = historical.index.astype(int)
        ax.plot(
            hist_years,
            historical.values,
            color="black",
            linewidth=1.4,
            label="Historical",
        )
        if len(hist_years) > 0 and len(fc_years) > 0:
            ax.plot(
                [hist_years[-1], fc_years[0]],
                [float(historical.iloc[-1]), float(fc_ts.iloc[0])],
                color=PALETTE_CATEGORICAL[0],
                linewidth=1.0,
                linestyle="--",
            )

    ax.plot(
        fc_years,
        fc_ts.values,
        color=PALETTE_CATEGORICAL[0],
        linewidth=1.6,
        linestyle="-",
        marker="o",
        markersize=4,
        label="VECM Forecast",
    )

    if len(fc_years) > 0:
        ax.axvline(fc_years[0] - 0.5, color="grey", linewidth=0.8, linestyle=":")

    ax.set_xlabel("Year")
    ax.set_ylabel(indicator)
    ax.set_title(f"VECM Forecast — {country}: {indicator}")
    ax.legend(fontsize=8)
    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
