"""Macro-cycle suggestion plots.

Provides visualisations for the FCI, cycle-phase classification, asset-class
tilts, GICS sector tilts, and geographic allocation tilts produced by the
``macropy.analysis.suggestion`` sub-package.

Functions
---------
plot_yield_curve_signals
    Three-panel line chart of yield-curve slope, real LT yield, real short rate.
plot_fci_heatmap
    Country × year heatmap of Synthetic FCI values.
plot_fci_timeseries
    Time-series line chart of FCI for selected countries.
plot_cycle_phase_heatmap
    Country × year heatmap of four-quadrant economic clock phases.
plot_asset_class_tilts
    Annotated country × asset-class tilt heatmap.
plot_sector_tilts_heatmap
    Annotated country × GICS-L1 sector tilt heatmap.
plot_sector_tilts_country
    Ranked bar chart of GICS-L1 tilts for a single :class:`SuggestionOutput`.
plot_geographic_tilts
    Average regional tilt bar chart.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from macropy.config.plots.config_base import (
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_POSITIVE,
    FIGURE_SIZE,
    FIGURE_SIZE_WIDE,
    PALETTE_CATEGORICAL,
)
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_yield_curve_signals",
    "plot_fci_heatmap",
    "plot_fci_timeseries",
    "plot_cycle_phase_heatmap",
    "plot_asset_class_tilts",
    "plot_sector_tilts_heatmap",
    "plot_sector_tilts_country",
    "plot_geographic_tilts",
    "plot_predict_cycle_heatmap",
    "plot_predict_cycle_probs",
]

# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

_YC_COLS = ["YIELD_CURVE_SLOPE", "REAL_YIELD_LT", "REAL_SHORT_RATE"]
_YC_TITLES = {
    "YIELD_CURVE_SLOPE": "Yield Curve Slope (pp)",
    "REAL_YIELD_LT": "Real Long-Term Yield (%)",
    "REAL_SHORT_RATE": "Real Short Rate (%)",
}

# 4-phase colour map: contraction(0) → slowdown(1) → recovery(2) → expansion(3)
_PHASE_CMAP = ListedColormap(["#c0392b", "#f0b27a", "#82e0aa", "#3aaa6e"])
_PHASE_NUMERIC = {"contraction": 0, "slowdown": 1, "recovery": 2, "expansion": 3}

_G7 = ["US", "DE", "GB", "JP", "FR", "IT", "CA"]

_AC_LABELS = {
    "ac__gov_bonds_long": "Gov Bonds (L)",
    "ac__gov_bonds_short": "Gov Bonds (S)",
    "ac__equities_broad": "Equities",
    "ac__commodities": "Commodities",
    "ac__real_estate": "Real Estate",
    "ac__cash": "Cash",
    "ac__fx_usd": "FX (USD)",
}


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _resolve_year(df: pd.DataFrame, year: Optional[int]) -> int:
    """Return *year* if given, else the latest year in the MultiIndex."""
    return year if year is not None else int(df.index.get_level_values(1).max())


def _tilt_heatmap(
    df: pd.DataFrame,
    ax,
    cmap: str = "RdYlGn",
    vmin: float = -2.0,
    vmax: float = 2.0,
    ann_fontsize: int = 7,
):
    """Draw an annotated tilt heatmap onto *ax*.

    Returns the AxesImage so the caller can attach a colorbar.
    """
    im = ax.imshow(df.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(len(df.index)):
        for j in range(len(df.columns)):
            val = df.values[i, j]
            if not np.isnan(float(val)):
                ax.text(
                    j,
                    i,
                    f"{val:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=ann_fontsize,
                    color="black" if abs(float(val)) < 1.5 else "white",
                )
    return im


# ---------------------------------------------------------------------------
# Public plot functions
# ---------------------------------------------------------------------------


def plot_yield_curve_signals(
    enriched: pd.DataFrame,
    countries: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Three-panel line chart: yield curve slope, real LT yield, real short rate.

    Parameters
    ----------
    enriched:
        MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel — typically
        ``AnnualFetcher.enriched``.
    countries:
        ISO-2 codes to plot.  ``None`` defaults to the first 8 areas in
        the panel (capped for readability).
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    avail = [c for c in _YC_COLS if c in enriched.columns]
    if not avail:
        fig, ax = plt.subplots(figsize=figsize or (8, 3))
        ax.text(
            0.5,
            0.5,
            "OECD interest-rate data not available\n(host unreachable or skip_oecd=True)",
            ha="center",
            va="center",
            fontsize=12,
            color=COLOR_NEUTRAL,
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        add_watermark(fig)
        save_or_show(fig, save_path, show)
        return fig

    all_areas = enriched.index.get_level_values(0).unique().tolist()
    selected = list(countries) if countries else all_areas[:8]

    n = len(avail)
    fig, axes = plt.subplots(1, n, figsize=figsize or (5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, avail):
        for i, area in enumerate(selected):
            try:
                s = enriched.loc[area][col].dropna()
            except KeyError:
                continue
            if s.empty:
                continue
            ax.plot(
                s.index,
                s.values,
                label=area,
                color=PALETTE_CATEGORICAL[i % len(PALETTE_CATEGORICAL)],
                linewidth=1.6,
            )
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
        ax.set_title(_YC_TITLES.get(col, col), fontsize=11)
        ax.set_xlabel("Year")
        ax.legend(fontsize=8, ncol=2)
        apply_style(ax)

    fig.suptitle(
        "Yield Curve Signals — Selected Countries",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_fci_heatmap(
    panel_fci: pd.DataFrame,
    min_coverage: float = 0.5,
    start_year: int = 2000,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Country × year heatmap of Synthetic FCI values.

    Red = tight financial conditions; green = loose.

    Parameters
    ----------
    panel_fci:
        MultiIndex ``(REF_AREA, TIME_PERIOD)`` DataFrame with an ``fci``
        column, as returned by :meth:`SyntheticFCI.fit_transform`.
    min_coverage:
        Minimum fraction of non-NaN cells for a country to be included.
    start_year:
        Discard years before this value.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    pivot = (
        panel_fci["fci"].unstack(level=1).loc[:, lambda df: df.columns >= start_year]
    )
    pivot = pivot[pivot.notna().mean(axis=1) >= min_coverage]
    if pivot.empty:
        raise ValueError(
            "No countries meet the coverage threshold for the FCI heatmap."
        )

    n_rows = len(pivot)
    fig, ax = make_figure(ax, figsize or (16, max(4, n_rows * 0.35)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title(
        "Synthetic FCI — Tightness Heatmap  (red = tight  ·  green = loose)",
        fontsize=13,
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax, label="FCI z-score  (positive = tight)")
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_fci_timeseries(
    panel_fci: pd.DataFrame,
    countries: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """FCI time-series for selected countries.

    Parameters
    ----------
    panel_fci:
        MultiIndex ``(REF_AREA, TIME_PERIOD)`` DataFrame with an ``fci``
        column.
    countries:
        ISO-2 codes.  ``None`` defaults to G7 countries present in the panel.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    all_areas = panel_fci.index.get_level_values(0).unique().tolist()
    selected = list(countries) if countries else [c for c in _G7 if c in all_areas][:10]

    fig, ax = make_figure(ax, figsize or FIGURE_SIZE_WIDE)
    for i, area in enumerate(selected):
        try:
            s = panel_fci.loc[area]["fci"].dropna()
        except KeyError:
            continue
        if s.empty:
            continue
        ax.plot(
            s.index,
            s.values,
            label=area,
            color=PALETTE_CATEGORICAL[i % len(PALETTE_CATEGORICAL)],
            linewidth=1.8,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title("Synthetic Financial Conditions Index", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("FCI  (positive = tight)")
    ax.legend(fontsize=9, ncol=max(1, len(selected) // 4))
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_cycle_phase_heatmap(
    suggestion_df: pd.DataFrame,
    start_year: int = 2000,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Country × year heatmap of economic clock phases.

    Colour scale: green = expansion, red = contraction.

    Parameters
    ----------
    suggestion_df:
        MultiIndex ``(REF_AREA, TIME_PERIOD)`` DataFrame with an
        ``economic_phase`` column, as returned by
        :meth:`CycleSuggestionEngine.to_dataframe`.
    start_year:
        Discard years before this value.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    pivot = (
        suggestion_df["economic_phase"]
        .map(_PHASE_NUMERIC)
        .unstack(level=1)
        .loc[:, lambda df: df.columns >= start_year]
    )
    n_rows = len(pivot)
    fig, ax = make_figure(ax, figsize or (16, max(4, n_rows * 0.4)))
    im = ax.imshow(pivot.values, aspect="auto", cmap=_PHASE_CMAP, vmin=-0.5, vmax=3.5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title(
        "Economic Clock Phase — Country Heatmap", fontsize=13, fontweight="bold"
    )
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["Contraction", "Slowdown", "Recovery", "Expansion"])
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_asset_class_tilts(
    suggestion_df: pd.DataFrame,
    year: Optional[int] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Annotated country × asset-class tilt heatmap.

    Parameters
    ----------
    suggestion_df:
        Output of :meth:`CycleSuggestionEngine.to_dataframe`.
    year:
        Target year.  ``None`` uses the latest year with data.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    yr = _resolve_year(suggestion_df, year)
    ac_cols = [c for c in suggestion_df.columns if c.startswith("ac__")]
    df = (
        suggestion_df.xs(yr, level=1)[ac_cols]
        .rename(columns=_AC_LABELS)
        .sort_index()
        .dropna(how="all")
    )
    n_rows = len(df)
    fig, ax = make_figure(ax, figsize or (10, max(4, n_rows * 0.45)))
    im = _tilt_heatmap(df, ax)
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(df.index, fontsize=8)
    ax.set_title(
        f"Asset Class Tilt Scores — {yr}  (−2 UW → +2 OW)",
        fontsize=13,
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax, label="Tilt")
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_sector_tilts_heatmap(
    suggestion_df: pd.DataFrame,
    year: Optional[int] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Annotated country × GICS-L1 sector tilt heatmap.

    Parameters
    ----------
    suggestion_df:
        Output of :meth:`CycleSuggestionEngine.to_dataframe`.
    year:
        Target year.  ``None`` uses the latest year with data.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    yr = _resolve_year(suggestion_df, year)
    sec_cols = [c for c in suggestion_df.columns if c.startswith("sec__")]
    labels = {c: c.replace("sec__", "").title().replace("_", "\n") for c in sec_cols}
    df = (
        suggestion_df.xs(yr, level=1)[sec_cols]
        .rename(columns=labels)
        .sort_index()
        .dropna(how="all")
    )
    n_rows = len(df)
    fig, ax = make_figure(ax, figsize or (15, max(4, n_rows * 0.45)))
    im = _tilt_heatmap(df, ax, ann_fontsize=6)
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(df.index, fontsize=8)
    ax.set_title(
        f"GICS L1 Sector Tilt Scores — {yr}  (−2 UW → +2 OW)",
        fontsize=13,
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax, label="Tilt")
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_sector_tilts_country(
    result: "SuggestionOutput",  # noqa: F821
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Ranked bar chart of GICS-L1 sector tilts for a single country/year.

    Parameters
    ----------
    result:
        A single :class:`~macropy.analysis.suggestion.SuggestionOutput`.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ranked = result.sectors.ranked()
    names = [x[0].replace("_", " ").title() for x in ranked]
    vals = [x[1] for x in ranked]
    colors = [
        COLOR_POSITIVE if v > 0 else (COLOR_NEGATIVE if v < 0 else COLOR_NEUTRAL)
        for v in vals
    ]

    fig, ax = make_figure(ax, figsize or FIGURE_SIZE)
    ax.bar(names, vals, color=colors, edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Tilt  (−2 UW → +2 OW)")
    phase = result.cycle_position.economic_phase.upper()
    ax.set_title(
        f"GICS L1 Sector Rankings — {result.ref_area} {result.time_period}  [{phase}]",
        fontsize=13,
        fontweight="bold",
    )
    apply_style(ax)
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_geographic_tilts(
    suggestion_df: pd.DataFrame,
    year: Optional[int] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    ax: Optional[Axes] = None,
) -> Figure:
    """Average regional allocation tilt bar chart for a given year.

    Parameters
    ----------
    suggestion_df:
        Output of :meth:`CycleSuggestionEngine.to_dataframe`.
    year:
        Target year.  ``None`` uses the latest year with data.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    yr = _resolve_year(suggestion_df, year)
    geo_cols = [c for c in suggestion_df.columns if c.startswith("geo__")]
    labels = {c: c.replace("geo__", "").replace("_", " ").title() for c in geo_cols}
    df = (
        suggestion_df.xs(yr, level=1)[geo_cols]
        .rename(columns=labels)
        .sort_index()
        .dropna(how="all")
    )
    means = df.mean().sort_values(ascending=True)
    colors = [
        COLOR_POSITIVE if v > 0 else (COLOR_NEGATIVE if v < 0 else COLOR_NEUTRAL)
        for v in means.values
    ]

    fig, ax = make_figure(ax, figsize or (8, 4))
    ax.barh(means.index, means.values, color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-2.2, 2.2)
    ax.set_xlabel("Average Tilt  (−2 UW → +2 OW)")
    ax.set_title(
        f"Average Regional Allocation Tilts — {yr}",
        fontsize=13,
        fontweight="bold",
    )
    apply_style(ax)
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# predict_cycle() output plots
# ---------------------------------------------------------------------------


def plot_predict_cycle_heatmap(
    forecast_df: pd.DataFrame,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Phase-colour heatmap of ``predict_cycle()`` output.

    Rows = countries, columns = forecast year.  Cell colour encodes the
    predicted ``phase_label``; annotation shows ``recession_prob`` as a
    percentage.

    Parameters
    ----------
    forecast_df:
        DataFrame returned by :meth:`CycleSuggestionEngine.predict_cycle`.
        Index: ``(REF_AREA, TIME_PERIOD)``.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if forecast_df.empty:
        fig, ax = plt.subplots(figsize=figsize or (8, 3))
        ax.text(0.5, 0.5, "No forecast data", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_or_show(fig, save_path, show)
        return fig

    phase_pivot = (
        forecast_df["phase_label"].map(_PHASE_NUMERIC).unstack(level=1).sort_index()
    )
    rec_pivot = (
        forecast_df["recession_prob"]
        .unstack(level=1)
        .reindex(index=phase_pivot.index, columns=phase_pivot.columns)
    )

    n_rows, n_cols = phase_pivot.shape
    fig, ax = plt.subplots(
        figsize=figsize or (max(6, n_cols * 1.4), max(4, n_rows * 0.45))
    )
    im = ax.imshow(
        phase_pivot.values, aspect="auto", cmap=_PHASE_CMAP, vmin=-0.5, vmax=3.5
    )

    for i in range(n_rows):
        for j in range(n_cols):
            rp = rec_pivot.iloc[i, j]
            if not np.isnan(float(rp)):
                ax.text(
                    j,
                    i,
                    f"{rp:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if float(rp) < 0.6 else "white",
                )

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([str(y) for y in phase_pivot.columns], fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(phase_pivot.index, fontsize=8)
    ax.set_xlabel("Forecast Year")
    ax.set_title(
        "predict_cycle() — Forecast Phase Map  (annotation = recession prob)",
        fontsize=12,
        fontweight="bold",
    )
    cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(
        ["Contraction", "Slowdown", "Recovery", "Expansion"], fontsize=8
    )
    add_watermark(fig)
    plt.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_predict_cycle_probs(
    forecast_df: pd.DataFrame,
    countries: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Stacked probability bar chart for each (country, forecast year).

    Each bar shows the full phase probability distribution returned by
    ``predict_cycle()``.  Countries are arranged in a grid; each panel
    has one bar per forecast year.

    Parameters
    ----------
    forecast_df:
        DataFrame returned by :meth:`CycleSuggestionEngine.predict_cycle`.
        Index: ``(REF_AREA, TIME_PERIOD)``.
    countries:
        Subset of country codes to display.  ``None`` uses all.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _PROB_COLS = [
        ("expansion_prob", "#3aaa6e", "Expansion"),
        ("recovery_prob", "#82e0aa", "Recovery"),
        ("overheating_prob", "#f0b27a", "Overheating"),
        ("stagflation_prob", "#e59866", "Stagflation"),
        ("recession_prob", "#c0392b", "Recession"),
    ]

    all_areas = forecast_df.index.get_level_values(0).unique().tolist()
    selected = list(countries) if countries else all_areas[:12]

    n = len(selected)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or (ncols * 3.5, nrows * 3.0),
        sharey=True,
    )
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for idx, area in enumerate(selected):
        ax = axes_flat[idx]
        try:
            sub = forecast_df.loc[area]
        except KeyError:
            ax.set_visible(False)
            continue
        years = [str(y) for y in sub.index.tolist()]
        x = np.arange(len(years))
        bottom = np.zeros(len(years))
        for col, color, label in _PROB_COLS:
            if col in sub.columns:
                vals = sub[col].fillna(0).values.astype(float)
                ax.bar(
                    x,
                    vals,
                    bottom=bottom,
                    color=color,
                    label=label if idx == 0 else None,
                    width=0.7,
                )
                bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(years, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(area, fontsize=10, fontweight="bold")
        ax.axhline(0.5, color="grey", linewidth=0.6, linestyle=":")
        apply_style(ax)

    # Hide unused axes
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Single legend
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )
    fig.suptitle(
        "predict_cycle() — Phase Probability Distribution by Country",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.07, 1, 0.97])
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
