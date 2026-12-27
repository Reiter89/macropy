"""Regime analysis plots: Markov switching, cycle dating, concordance, rankings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from macropy.config import ANNUAL_ANALYSIS_INDICATORS, AREA_COL, TIME_COL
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
    "plot_markov_probs",
    "plot_markov_ic",
    "plot_regime_summary",
    "plot_rankings_over_time",
    "plot_cycle_dating",
    "plot_concordance_heatmap",
    "plot_common_cycle",
    "plot_synchronisation_forecast",
]


def plot_markov_probs(
    detector: "MarkovRegimeDetector",  # noqa: F821
    country: str,
    smoothed: bool = True,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Stacked-area chart of Markov regime probabilities for a country.

    Parameters
    ----------
    detector:
        Fitted :class:`~macropy.analysis.MarkovRegimeDetector`.
    country:
        REF_AREA code to plot.
    smoothed:
        When ``True`` (default) use smoothed probabilities.
        When ``False`` use filtered probabilities.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if smoothed:
        probs = detector.smoothed_probs(country)
        kind = "Smoothed"
    else:
        probs = detector.filtered_probs(country)
        kind = "Filtered"

    _regime_fill = {
        "expansion": COLOR_POSITIVE,
        "recession": COLOR_NEGATIVE,
    }
    default_colors = list(PALETTE_CATEGORICAL)

    fig, ax = make_figure(None, figsize or FIGURE_SIZE_WIDE)

    ordered_cols = sorted(
        probs.columns,
        key=lambda c: 0 if "expansion" in c else (1 if "recession" in c else 2),
    )

    bottom = np.zeros(len(probs))
    for i, col in enumerate(ordered_cols):
        color = _regime_fill.get(col, default_colors[i % len(default_colors)])
        ax.fill_between(
            probs.index.astype(int),
            bottom,
            bottom + probs[col].values,
            alpha=0.55,
            color=color,
            label=col,
        )
        bottom += probs[col].values

    ax.axhline(0.5, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(int(probs.index.min()), int(probs.index.max()))
    ax.set_xlabel(TIME_COL)
    ax.set_ylabel("Regime probability")
    ax.set_title(f"{country} — {kind} Markov Regime Probabilities")
    ax.legend(fontsize=9, loc="upper left")
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_markov_ic(
    ic_table: pd.DataFrame,
    country: str,
    ic: str = "bic",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Line chart of AIC / BIC by number of Markov states for a country.

    Parameters
    ----------
    ic_table:
        DataFrame with columns ``n_states``, ``aic``, ``bic`` — the
        ``"ic_table"`` key from :meth:`MarkovRegimeDetector.select_n_states`.
    country:
        REF_AREA code used for the title.
    ic:
        Which IC to highlight as the selection criterion.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if "n_states" not in ic_table.columns:
        raise ValueError("ic_table must have 'n_states' column.")

    n_states = ic_table["n_states"].tolist()
    fig, ax = make_figure(None, figsize or FIGURE_SIZE)

    for criterion, color, lw in [
        ("aic", PALETTE_CATEGORICAL[0], 1.2),
        ("bic", PALETTE_CATEGORICAL[1], 1.2),
    ]:
        if criterion in ic_table.columns:
            vals = ic_table[criterion].astype(float).tolist()
            style = "-" if criterion == ic else "--"
            ax.plot(
                n_states,
                vals,
                color=color,
                linestyle=style,
                linewidth=lw,
                marker="o",
                markersize=5,
                label=criterion.upper(),
            )

    ic_vals = ic_table[ic].astype(float).tolist() if ic in ic_table.columns else []
    if ic_vals:
        best_idx = int(np.argmin(ic_vals))
        best_k = n_states[best_idx]
        ax.axvline(
            best_k, color="red", linewidth=0.9, linestyle=":", label=f"Best k={best_k}"
        )

    ax.set_xlabel("Number of states (k)")
    ax.set_ylabel("Information criterion")
    ax.set_title(f"Markov State Selection — {country}")
    ax.set_xticks(n_states)
    ax.legend(fontsize=8)
    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_regime_summary(
    detector: "RegimeDetector",  # noqa: F821
    regimes: Optional[pd.Series] = None,
    lookback_years: int = 10,
) -> pd.Series:
    """Display regime-label table, frequency summary, and expansion share.

    Parameters
    ----------
    detector:
        Fitted :class:`~macropy.analysis.RegimeDetector`.
    regimes:
        Pre-computed regime Series from ``detector.detect()``.  When ``None``
        ``detect()`` is called internally.
    lookback_years:
        How many trailing years to show in the label table.

    Returns
    -------
    pandas.Series
        The full regime label Series (MultiIndex ``REF_AREA × TIME_PERIOD``).
    """
    from IPython.display import display as _display  # noqa: PLC0415

    if regimes is None:
        regimes = detector.detect()

    _display(
        regimes.unstack(level=0)
        .tail(lookback_years)
        .style.background_gradient(cmap="RdYlGn", axis=None)
        .set_caption("Regime labels (last 10 years)")
    )
    _display(detector.summary())

    exp_share = (
        detector.detect_binary(positive="expansion")
        .groupby(level=0)
        .mean()
        .mul(100)
        .round(1)
        .rename("expansion_%")
        .to_frame()
        .sort_values("expansion_%", ascending=False)
    )
    _display(
        exp_share.style.bar(subset="expansion_%", color=COLOR_POSITIVE)
        .format("{:.1f}%")
        .set_caption("Expansion share by country (%)")
    )
    return regimes


def plot_rankings_over_time(
    ca: "ComparativeAnalysis",  # noqa: F821
    group: str,
    indicators: Optional[Sequence[str]] = None,
    labels: Optional[Dict[str, str]] = None,
    lookback: int = 8,
) -> None:
    """Display ranked tables for each indicator (1 = best performer).

    Parameters
    ----------
    ca:
        :class:`~macropy.analysis.ComparativeAnalysis` instance.
    group:
        Country group name or alias.
    indicators:
        List of indicator codes to rank.  When ``None`` defaults to
        :data:`~macropy.config.ANNUAL_ANALYSIS_INDICATORS`.
    labels:
        Optional mapping ``{code: display_label}``.  Falls back to the code.
    lookback:
        Number of trailing years to display per table.
    """
    from IPython.display import display as _display  # noqa: PLC0415

    from macropy.config.data.fetchers.imf.config_imf_annual import (  # noqa: PLC0415
        IMF_ALL_INDICATORS,
    )

    _labels = labels or {}
    _indicators = indicators if indicators is not None else ANNUAL_ANALYSIS_INDICATORS
    for indicator in _indicators:
        label = _labels.get(indicator, IMF_ALL_INDICATORS.get(indicator, indicator))
        ranks = ca.rank_over_time(group=group, indicator=indicator)
        _display(
            ranks.tail(lookback)
            .style.background_gradient(cmap="RdYlGn_r", axis=None)
            .set_caption(label)
        )


def plot_cycle_dating(
    cd: "CycleDating",  # noqa: F821
    country: str,
    indicator: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Time-series with peak ▲ and trough ▼ markers from :class:`CycleDating`.

    Parameters
    ----------
    cd:
        Fitted :class:`~macropy.analysis.CycleDating` instance.
    country:
        REF_AREA code.
    indicator:
        Column to plot.  Defaults to the indicator used in *cd*.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ind = indicator or cd._indicator
    panel = cd._panel
    try:
        ts = panel.loc[country][ind].dropna().sort_index()
    except KeyError:
        raise KeyError(f"Country '{country}' not found in panel.")

    turning_pts = cd.detect_peaks_troughs()
    country_pts = (
        turning_pts[turning_pts[AREA_COL] == country]
        if AREA_COL in turning_pts.columns
        else pd.DataFrame()
    )

    fig, ax = make_figure(None, figsize or FIGURE_SIZE)
    ax.plot(
        ts.index.astype(int),
        ts.values,
        color=PALETTE_CATEGORICAL[0],
        linewidth=1.5,
        label=ind,
    )

    if not country_pts.empty:
        for _, row in country_pts.iterrows():
            yr = (
                int(row[TIME_COL]) if TIME_COL in row.index else int(row.get("year", 0))
            )
            kind = row.get("type", "")
            if yr in ts.index:
                val = float(ts.loc[yr])
                if kind == "peak":
                    ax.annotate(
                        "▲",
                        xy=(yr, val),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha="center",
                        fontsize=10,
                        color=COLOR_POSITIVE,
                    )
                elif kind == "trough":
                    ax.annotate(
                        "▼",
                        xy=(yr, val),
                        xytext=(0, -14),
                        textcoords="offset points",
                        ha="center",
                        fontsize=10,
                        color=COLOR_NEGATIVE,
                    )

    ax.set_xlabel("Year")
    ax.set_ylabel(ind)
    ax.set_title(f"Business Cycle Turning Points — {country}")
    ax.legend(fontsize=9)
    apply_style(ax)
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_concordance_heatmap(
    matrix: pd.DataFrame,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Pairwise cycle concordance heatmap.

    Parameters
    ----------
    matrix:
        Square DataFrame of pairwise concordance indices (0–1) as returned
        by :meth:`CycleDating.synchronisation_matrix`.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n = len(matrix)
    fig, ax = make_figure(None, figsize or (max(6, n // 2 + 2), max(5, n // 2 + 1)))

    im = ax.imshow(matrix.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, label="Concordance Index")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(matrix.index, fontsize=8)

    for i in range(n):
        for j in range(n):
            val = float(matrix.iloc[i, j])
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black" if 0.3 < val < 0.7 else "white",
            )

    ax.set_title("Business Cycle Concordance Matrix")
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# CommonCycleModel visualisations
# ---------------------------------------------------------------------------

import matplotlib.pyplot as plt  # noqa: E402


def plot_common_cycle(
    ccm: "CommonCycleModel",  # noqa: F821
    expansion: Optional[pd.Series] = None,
    horizon: int = 1,
    n_countries: int = 15,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Three-panel summary of a fitted :class:`CommonCycleModel`.

    Top panel — common factor time-series with ±1σ band.
    Middle panel — per-country expansion-rate heat-strip (actuals, optional).
    Bottom panel — forecast P(expansion) by country at *horizon*.

    Parameters
    ----------
    ccm:
        Fitted :class:`~macropy.analysis.CommonCycleModel`.
    expansion:
        Binary ``(REF_AREA, TIME_PERIOD)`` Series (1 = expansion) used to
        overlay actuals on the factor panel.  Optional.
    horizon:
        Forecast horizon to annotate in the bottom panel.  Default 1.
    n_countries:
        Max countries in the bottom panel.  Default 15.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    factor = ccm._factor  # type: ignore[attr-defined]
    if factor is None:
        raise ValueError("CommonCycleModel is not fitted.")

    probs = ccm.forecast_expansion_probs(horizon=horizon).sort_values(ascending=False)
    top_countries = probs.index[:n_countries].tolist()

    n_panels = 3 if expansion is not None else 2
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=figsize or (14, 4 * n_panels),
        gridspec_kw={"height_ratios": [2, 1, 2][:n_panels]},
    )

    # ---- Panel 0: common factor ----
    ax0 = axes[0]
    sigma = float(factor.std()) if len(factor) > 1 else 1.0
    ax0.fill_between(
        factor.index,
        factor.values - sigma,
        factor.values + sigma,
        alpha=0.15,
        color="steelblue",
        label="±1σ band",
    )
    ax0.plot(
        factor.index,
        factor.values,
        color="steelblue",
        linewidth=2.0,
        label="Common factor",
    )
    ax0.axhline(
        float(factor.mean()), color="grey", linewidth=0.8, linestyle="--", label="Mean"
    )
    ax0.set_ylabel("Factor level")
    ax0.set_title(
        f"Common Cycle Factor  (method={ccm._method})",  # type: ignore[attr-defined]
        fontsize=11,
        fontweight="bold",
    )
    ax0.legend(fontsize=8)
    apply_style(ax0)

    # ---- Panel 1 (if expansion supplied): country heat-strip ----
    panel_idx = 1
    if expansion is not None:
        ax1 = axes[panel_idx]
        exp_df = expansion.reset_index().rename(columns={expansion.name or 0: "exp"})
        if exp_df.columns.tolist()[:2] != ["REF_AREA", "TIME_PERIOD"]:
            exp_df.columns = pd.Index(["REF_AREA", "TIME_PERIOD", "exp"])
        pivot_e = exp_df.pivot(index="REF_AREA", columns="TIME_PERIOD", values="exp")
        pivot_e = pivot_e.loc[
            [c for c in top_countries if c in pivot_e.index],
            :,
        ]
        ax1.imshow(
            pivot_e.values,
            aspect="auto",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
        )
        ax1.set_yticks(range(len(pivot_e)))
        ax1.set_yticklabels(pivot_e.index, fontsize=7)
        ax1.set_xticks(range(len(pivot_e.columns)))
        ax1.set_xticklabels(pivot_e.columns, rotation=45, ha="right", fontsize=7)
        ax1.set_title("Expansion indicator (1=expansion)", fontsize=10)
        panel_idx += 1

    # ---- Last panel: forecast P(expansion) bar ----
    ax2 = axes[panel_idx]
    top_probs = probs.loc[top_countries]
    colors = [
        COLOR_POSITIVE if v >= 0.6 else (COLOR_NEGATIVE if v <= 0.4 else COLOR_NEUTRAL)
        for v in top_probs.values
    ]
    ax2.bar(range(len(top_probs)), top_probs.values, color=colors, width=0.7)
    ax2.axhline(0.5, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks(range(len(top_probs)))
    ax2.set_xticklabels(top_probs.index, rotation=45, ha="right", fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("P(expansion)")
    ax2.set_title(
        f"Forecast P(Expansion) at h={horizon} — top {len(top_probs)} countries",
        fontsize=11,
        fontweight="bold",
    )
    apply_style(ax2)

    fig.suptitle("Common Business Cycle Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_synchronisation_forecast(
    sync_df: pd.DataFrame,
    title: str = "Forward-Looking Cycle Synchronisation Matrix",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Heatmap of the forward-looking synchronisation matrix from ``CommonCycleModel``.

    Identical layout to :func:`plot_concordance_heatmap` but with a
    different title/context to distinguish the *predicted* matrix from the
    historical one.

    Parameters
    ----------
    sync_df:
        Square DataFrame of predicted convergence scores [0, 1] as returned
        by :meth:`~macropy.analysis.CommonCycleModel.synchronisation_forecast`.
    title:
        Plot title.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n = len(sync_df)
    fig, ax = make_figure(None, figsize or (max(6, n // 2 + 2), max(5, n // 2 + 1)))
    im = ax.imshow(sync_df.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    fig.colorbar(
        im, ax=ax, label="Predicted synchronisation [0 = divergent, 1 = aligned]"
    )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(sync_df.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(sync_df.index, fontsize=8)
    for i in range(n):
        for j in range(n):
            val = float(sync_df.iloc[i, j])
            if not np.isnan(val):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if 0.3 < val < 0.75 else "white",
                )
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
