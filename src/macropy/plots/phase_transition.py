"""Phase transition plots: transition matrix heatmap, forward probability
stacked-area, and phase duration bar / survival curve charts.

Functions
---------
plot_phase_transition  — heatmap + forward probability fan for a country
plot_phase_duration    — elapsed vs median bar + Kaplan-Meier survival curve
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from macropy.config.plots.config_plots_base import (
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_POSITIVE,
    FIGURE_SIZE_WIDE,
    PALETTE_CATEGORICAL,
)
from macropy.plots.base import add_watermark, apply_style, save_or_show

logger = logging.getLogger(__name__)

__all__ = ["plot_phase_transition", "plot_phase_duration"]

# Phase colours — consistent with economic_clock and phase_forecast modules.
_PHASE_COLORS: dict[str, str] = {
    "expansion": COLOR_POSITIVE,
    "recovery": "#82e0aa",
    "overheating": "#f39c12",
    "slowdown": "#f0b27a",
    "stagflation": "#e74c3c",
    "recession": COLOR_NEGATIVE,
    "deflation": "#5dade2",
    "unknown": COLOR_NEUTRAL,
}


def plot_phase_transition(
    ptm: "PhaseTransitionMatrix",  # noqa: F821
    country: Optional[str] = None,
    horizon: int = 5,
    current_phase: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Two-panel chart: transition matrix heatmap + forward probability fan.

    Parameters
    ----------
    ptm:
        A fitted :class:`~macropy.analysis.PhaseTransitionMatrix`.
    country:
        REF_AREA code.  ``None`` or ``"pooled"`` for the pooled matrix.
    horizon:
        Number of years ahead for the forward probability chart (default 5).
    current_phase:
        Starting phase for the forward probability chart.  When ``None``,
        the first phase in ``ptm.phases`` is used as a placeholder.
    figsize:
        Figure size.  Defaults to ``(14, 5)``.
    save_path, show:
        Standard output kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    tm = ptm.transition_matrix(country)
    phases = ptm.phases

    current = current_phase or (phases[0] if phases else "expansion")
    fwd = ptm.n_step_probs(current_phase=current, n=horizon, country=country)

    label = country or "Pooled"
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize or FIGURE_SIZE_WIDE)

    # ---- Left: Transition matrix heatmap ----
    data = tm.values
    im = ax_left.imshow(data, vmin=0.0, vmax=1.0, cmap="YlOrRd", aspect="auto")
    ax_left.set_xticks(range(len(phases)))
    ax_left.set_yticks(range(len(phases)))
    ax_left.set_xticklabels(phases, rotation=35, ha="right", fontsize=8)
    ax_left.set_yticklabels(phases, fontsize=8)
    ax_left.set_xlabel("To phase", fontsize=9)
    ax_left.set_ylabel("From phase", fontsize=9)
    ax_left.set_title(f"{label} — Transition Matrix", fontsize=10, fontweight="bold")
    for i in range(len(phases)):
        for j in range(len(phases)):
            val = data[i, j]
            text_color = "white" if val > 0.6 else "black"
            ax_left.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
    fig.colorbar(im, ax=ax_left, fraction=0.046, pad=0.04, label="Probability")

    # ---- Right: Stacked-area forward probability ----
    horizons = list(range(1, horizon + 1))
    palette = list(PALETTE_CATEGORICAL)
    colors = [
        _PHASE_COLORS.get(p, palette[i % len(palette)])
        for i, p in enumerate(fwd.columns)
    ]
    bottom = np.zeros(len(horizons))
    for i, phase in enumerate(fwd.columns):
        vals = fwd[phase].values
        ax_right.bar(
            horizons, vals, bottom=bottom, color=colors[i], alpha=0.8, label=phase
        )
        bottom += vals
    ax_right.set_xticks(horizons)
    ax_right.set_xlabel("Years ahead", fontsize=9)
    ax_right.set_ylabel("Probability", fontsize=9)
    ax_right.set_ylim(0, 1)
    ax_right.set_title(
        f"{label} — Forward Phase Probs (from '{current}')",
        fontsize=10,
        fontweight="bold",
    )
    ax_right.legend(fontsize=7, loc="upper right", ncol=2, framealpha=0.7)

    apply_style(ax_left)
    apply_style(ax_right)
    add_watermark(fig)
    fig.tight_layout()
    save_or_show(fig, save_path, show)
    return fig


def plot_phase_duration(
    pd_obj: "PhaseDuration",  # noqa: F821
    country: Optional[str] = None,
    phases: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Two-panel chart: elapsed vs median duration bars + survival curves.

    Parameters
    ----------
    pd_obj:
        A :class:`~macropy.analysis.PhaseDuration` instance.
    country:
        REF_AREA code for per-country statistics.  ``None`` for pooled.
    phases:
        Subset of phase names to show.  Defaults to all phases in the data.
    figsize:
        Figure size.
    save_path, show:
        Standard output kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    summary = pd_obj.summary(country)
    if summary.empty:
        raise ValueError("No duration data available to plot.")

    all_phases = list(summary.index)
    sel_phases = [p for p in (phases or all_phases) if p in all_phases]
    if not sel_phases:
        raise ValueError(f"None of the requested phases {phases} found in data.")

    label = country or "Pooled"
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize or FIGURE_SIZE_WIDE)

    # ---- Left: Elapsed vs median bar chart ----
    palette = list(PALETTE_CATEGORICAL)
    x = np.arange(len(sel_phases))
    bar_colors = [
        _PHASE_COLORS.get(p, palette[i % len(palette)])
        for i, p in enumerate(sel_phases)
    ]

    median_vals = [float(summary.loc[p, "median_duration"]) for p in sel_phases]
    elapsed_vals = [
        (
            float(summary.loc[p, "elapsed_years"])
            if not np.isnan(summary.loc[p, "elapsed_years"])
            else 0.0
        )
        for p in sel_phases
    ]

    ax_left.bar(x, median_vals, color=bar_colors, alpha=0.6, label="Median duration")
    ax_left.bar(
        x,
        elapsed_vals,
        color=bar_colors,
        alpha=1.0,
        label="Elapsed (current phase)",
        width=0.35,
    )
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(sel_phases, rotation=25, ha="right", fontsize=8)
    ax_left.set_ylabel("Years", fontsize=9)
    ax_left.set_title(
        f"{label} — Phase Duration vs Current Elapsed", fontsize=10, fontweight="bold"
    )
    ax_left.legend(fontsize=8)

    # p25/p75 error bars on median
    p25 = [float(summary.loc[p, "p25_duration"]) for p in sel_phases]
    p75 = [float(summary.loc[p, "p75_duration"]) for p in sel_phases]
    yerr_lo = [max(0, m - lo) for m, lo in zip(median_vals, p25)]
    yerr_hi = [max(0, hi - m) for hi, m in zip(p75, median_vals)]
    ax_left.errorbar(
        x,
        median_vals,
        yerr=[yerr_lo, yerr_hi],
        fmt="none",
        color="black",
        capsize=4,
        linewidth=1.2,
        zorder=5,
    )

    # ---- Right: Kaplan-Meier survival curves ----
    for i, phase in enumerate(sel_phases):
        surv_df = pd_obj.survival_curve(phase, country=country)
        if surv_df.empty:
            continue
        color = _PHASE_COLORS.get(phase, palette[i % len(palette)])
        ax_right.step(
            surv_df["years"],
            surv_df["survival_prob"],
            where="post",
            color=color,
            linewidth=2,
            label=phase,
        )

    ax_right.set_xlabel("Duration (years)", fontsize=9)
    ax_right.set_ylabel("Survival probability P(duration > t)", fontsize=9)
    ax_right.set_ylim(0, 1.05)
    ax_right.set_title(
        f"{label} — Kaplan-Meier Survival Curves", fontsize=10, fontweight="bold"
    )
    ax_right.legend(fontsize=8, loc="upper right")

    apply_style(ax_left)
    apply_style(ax_right)
    add_watermark(fig)
    fig.tight_layout()
    save_or_show(fig, save_path, show)
    return fig
