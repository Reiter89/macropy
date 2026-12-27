"""Pipeline backtest plots for :class:`PipelineBacktestResult`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from macropy.config.plots.config_base import (
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_POSITIVE,
)
from macropy.plots.base import add_watermark, apply_style, save_or_show

logger = logging.getLogger(__name__)

__all__ = ["plot_backtest_summary"]


def plot_backtest_summary(
    result: "PipelineBacktestResult",  # noqa: F821
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Four-panel summary of a :class:`PipelineBacktestResult`.

    Panels
    ------
    1. **Phase accuracy by horizon** — bar chart of mean accuracy per
       years-ahead bucket.  Dashed baseline = naïve (most-frequent-class)
       accuracy.
    2. **Brier score by horizon** — lower is better; dashed line at 0.25
       (equivalent to random 4-class prediction).
    3. **Phase accuracy by country** — horizontal bars sorted by accuracy.
       Colour: green ≥ 0.6, amber 0.4–0.6, red < 0.4.
    4. **Fold-level metrics over time** — line chart of ``phase_accuracy``
       and ``brier_score`` per fold, indexed by ``train_end`` year.

    Parameters
    ----------
    result:
        A :class:`~macropy.analysis.modelling.supervised.PipelineBacktestResult`
        object returned by :meth:`PipelineBacktest.run`.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize or (14, 9))
    ax_hor_acc, ax_hor_brier = axes[0]
    ax_country, ax_folds = axes[1]

    # ---------------------------------------------------------------
    # Panel 1 — accuracy by horizon
    # ---------------------------------------------------------------
    bh = result.by_horizon
    if not bh.empty and "years_ahead" in bh.columns and "phase_accuracy" in bh.columns:
        x = bh["years_ahead"].values
        acc = bh["phase_accuracy"].values
        colors_acc = [
            (
                COLOR_POSITIVE
                if v >= 0.6
                else (COLOR_NEUTRAL if v >= 0.4 else COLOR_NEGATIVE)
            )
            for v in acc
        ]
        ax_hor_acc.bar(x, acc, color=colors_acc, width=0.6, edgecolor="white")
        ax_hor_acc.axhline(
            0.4, color="grey", linewidth=0.9, linestyle="--", label="40 % baseline"
        )
        ax_hor_acc.set_xticks(x)
        ax_hor_acc.set_xticklabels([f"h={v}" for v in x], fontsize=9)
        ax_hor_acc.set_ylim(0, 1.05)
        ax_hor_acc.set_ylabel("Phase accuracy")
        ax_hor_acc.set_title(
            "Phase Accuracy by Horizon", fontsize=11, fontweight="bold"
        )
        ax_hor_acc.legend(fontsize=8)
    else:
        ax_hor_acc.text(0.5, 0.5, "No by-horizon data", ha="center", va="center")
        ax_hor_acc.set_axis_off()
    apply_style(ax_hor_acc)

    # ---------------------------------------------------------------
    # Panel 2 — Brier score by horizon
    # ---------------------------------------------------------------
    if not bh.empty and "brier_score" in bh.columns:
        brier = bh["brier_score"].values
        ax_hor_brier.bar(x, brier, color="steelblue", width=0.6, edgecolor="white")
        ax_hor_brier.axhline(
            0.25, color="grey", linewidth=0.9, linestyle="--", label="Random (0.25)"
        )
        ax_hor_brier.set_xticks(x)
        ax_hor_brier.set_xticklabels([f"h={v}" for v in x], fontsize=9)
        ax_hor_brier.set_ylabel("Brier score  (lower = better)")
        ax_hor_brier.set_title("Brier Score by Horizon", fontsize=11, fontweight="bold")
        ax_hor_brier.legend(fontsize=8)
    else:
        ax_hor_brier.text(0.5, 0.5, "No by-horizon data", ha="center", va="center")
        ax_hor_brier.set_axis_off()
    apply_style(ax_hor_brier)

    # ---------------------------------------------------------------
    # Panel 3 — accuracy by country (horizontal bar)
    # ---------------------------------------------------------------
    bc = result.by_country
    if not bc.empty and "phase_accuracy" in bc.columns:
        bc_sorted = bc.sort_values("phase_accuracy", ascending=True)
        countries = (
            bc_sorted["REF_AREA"].values
            if "REF_AREA" in bc_sorted.columns
            else bc_sorted.index.values
        )
        accs = bc_sorted["phase_accuracy"].values
        colors_c = [
            (
                COLOR_POSITIVE
                if v >= 0.6
                else (COLOR_NEUTRAL if v >= 0.4 else COLOR_NEGATIVE)
            )
            for v in accs
        ]
        # Cap to 25 countries for readability
        if len(countries) > 25:
            countries = countries[-25:]
            accs = accs[-25:]
            colors_c = colors_c[-25:]
        ax_country.barh(range(len(countries)), accs, color=colors_c, edgecolor="white")
        ax_country.axvline(0.4, color="grey", linewidth=0.9, linestyle="--")
        ax_country.set_yticks(range(len(countries)))
        ax_country.set_yticklabels(countries, fontsize=7)
        ax_country.set_xlim(0, 1.05)
        ax_country.set_xlabel("Phase accuracy")
        ax_country.set_title("Accuracy by Country", fontsize=11, fontweight="bold")
    else:
        ax_country.text(0.5, 0.5, "No by-country data", ha="center", va="center")
        ax_country.set_axis_off()
    apply_style(ax_country)

    # ---------------------------------------------------------------
    # Panel 4 — fold metrics over time
    # ---------------------------------------------------------------
    fm = result.metrics
    if not fm.empty and "train_end" in fm.columns:
        x_fold = fm["train_end"].values
        if "phase_accuracy" in fm.columns:
            ax_folds.plot(
                x_fold,
                fm["phase_accuracy"].values,
                label="Phase accuracy",
                color=COLOR_POSITIVE,
                linewidth=2.0,
                marker="o",
                markersize=4,
            )
        if "brier_score" in fm.columns:
            ax_folds2 = ax_folds.twinx()
            ax_folds2.plot(
                x_fold,
                fm["brier_score"].values,
                label="Brier score",
                color="steelblue",
                linewidth=1.5,
                linestyle="--",
                marker="s",
                markersize=3,
            )
            ax_folds2.set_ylabel("Brier score", color="steelblue", fontsize=9)
        ax_folds.set_xlabel("Train-end year")
        ax_folds.set_ylabel("Phase accuracy", color=COLOR_POSITIVE, fontsize=9)
        ax_folds.set_title(
            "Fold-Level Metrics Over Time", fontsize=11, fontweight="bold"
        )
        # Combine legends
        lines1, labels1 = ax_folds.get_legend_handles_labels()
        try:
            lines2, labels2 = ax_folds2.get_legend_handles_labels()
        except NameError:
            lines2, labels2 = [], []
        ax_folds.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    else:
        ax_folds.text(0.5, 0.5, "No fold data", ha="center", va="center")
        ax_folds.set_axis_off()
    apply_style(ax_folds)

    mean_acc = result.mean_metrics.get("phase_accuracy", float("nan"))
    mean_bs = result.mean_metrics.get("brier_score", float("nan"))
    acc_str = f"{mean_acc:.3f}" if np.isfinite(mean_acc) else "n/a"
    bs_str = f"{mean_bs:.4f}" if np.isfinite(mean_bs) else "n/a"
    fig.suptitle(
        f"Pipeline Backtest Summary  —  mean accuracy={acc_str}  "
        f"·  mean Brier={bs_str}",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig
