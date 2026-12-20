"""Private helpers shared across the economic plot submodules."""

from __future__ import annotations

from typing import Dict

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from macropy.config.plots.config_plots_economic import PHASE_COLORS

__all__: list[str] = []  # private — not exported from the package


def _get_timeseries(panel: pd.DataFrame, indicator: str) -> pd.DataFrame:
    """Return a country × year pivot for *indicator*."""
    if indicator not in panel.columns:
        raise KeyError(f"Indicator '{indicator}' not found in panel columns.")
    s = panel[indicator].dropna()
    return s.unstack(
        level=0
    ).sort_index()  # index=TIME_PERIOD (sorted), columns=REF_AREA


# Regime colour mapping
_REGIME_COLORS: Dict[str, str] = dict(PHASE_COLORS)


def _t2_ellipse(
    ax: Axes,
    points: np.ndarray,
    confidence: float = 0.95,
    color: str = "black",
    linestyle: str = "--",
    linewidth: float = 1.0,
) -> None:
    """Draw a Hotelling T² confidence ellipse for a set of 2D score points.

    Parameters
    ----------
    ax:
        Target axes.
    points:
        Array of shape ``(n, 2)`` — the 2D scores for one group.
    confidence:
        Confidence level (e.g. ``0.95``).  Uses the chi-squared approximation
        with 2 degrees of freedom, which is standard in chemometrics score
        plots.
    color, linestyle, linewidth:
        Ellipse appearance.
    """
    n = len(points)
    if n < 3:
        return
    mean = points.mean(axis=0)
    cov = np.cov(points.T)
    if cov.ndim < 2 or not np.all(np.isfinite(cov)):
        return

    try:
        from scipy.stats import chi2 as _chi2

        c2 = float(_chi2.ppf(confidence, df=2))
    except ImportError:
        _fallback = {0.90: 4.605, 0.95: 5.991, 0.99: 9.210}
        c2 = _fallback.get(round(confidence, 2), 5.991)

    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return

    # Sort by descending eigenvalue (largest axis first)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]

    with np.errstate(invalid="ignore"):
        width = 2.0 * np.sqrt(max(c2 * eigvals[0], 0.0))
        height = 2.0 * np.sqrt(max(c2 * eigvals[1], 0.0))

    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    ell = mpatches.Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
    )
    ax.add_patch(ell)


def _label_points(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    fontsize: int = 6,
    alpha: float = 0.65,
) -> None:
    """Add text annotations next to scatter points."""
    for xi, yi, lbl in zip(x, y, labels):
        ax.annotate(
            str(lbl),
            xy=(xi, yi),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=fontsize,
            alpha=alpha,
            ha="left",
        )
