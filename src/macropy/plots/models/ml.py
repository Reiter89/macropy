"""Machine-learning dimension-reduction plots: PCA and PLS-DA."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from macropy.config.plots.config_base import (
    COLOR_NEGATIVE,
    COLOR_NEUTRAL,
    COLOR_POSITIVE,
    PALETTE_CATEGORICAL,
)
from macropy.plots._helpers import _label_points, _t2_ellipse
from macropy.plots.base import add_watermark, apply_style, make_figure, save_or_show

logger = logging.getLogger(__name__)

__all__ = [
    "plot_pca_biplot",
    "plot_pca_scores",
    "plot_pca_cv",
    "plot_pca_summary",
    "plot_plsda_scores",
    "plot_plsda_vip",
    "plot_plsda_cv",
    "plot_plsda_summary",
]


def plot_pca_biplot(
    pca_model: "PCAModel",  # noqa: F821
    X: pd.DataFrame,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """PCA biplot: score scatter + loading arrows.

    Parameters
    ----------
    pca_model:
        Fitted :class:`~macropy.analysis.modelling.PCAModel`.
    X:
        The feature matrix used for ``pca_model.fit(X)``.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    scores = pca_model.scores(X)
    loadings = pca_model.loadings()

    fig, ax = make_figure(None, figsize or (9, 7))

    ax.scatter(
        scores.iloc[:, 0],
        scores.iloc[:, 1],
        alpha=0.55,
        s=30,
        color=PALETTE_CATEGORICAL[0],
        label="samples",
    )

    scale = (
        max(scores.iloc[:, 0].abs().max(), scores.iloc[:, 1].abs().max())
        / max(loadings.iloc[:, 0].abs().max(), loadings.iloc[:, 1].abs().max(), 1e-9)
        * 0.6
    )
    for feat in loadings.index:
        lx = float(loadings.loc[feat, loadings.columns[0]]) * scale
        ly = float(loadings.loc[feat, loadings.columns[1]]) * scale
        ax.annotate(
            feat,
            xy=(lx, ly),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=COLOR_NEGATIVE, lw=1.2),
            fontsize=7,
            color=COLOR_NEGATIVE,
        )

    ax.axhline(0, color=COLOR_NEUTRAL, linewidth=0.8, linestyle="--")
    ax.axvline(0, color=COLOR_NEUTRAL, linewidth=0.8, linestyle="--")
    ev = pca_model.explained_variance_ratio()
    ax.set_xlabel(f"PC1 ({ev[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%} var)" if len(ev) > 1 else "PC2")
    ax.set_title("PCA Biplot")
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_pca_scores(
    pca_model: "PCAModel",  # noqa: F821
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
    labels: Union[bool, str] = False,
    confidence: float = 0.95,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """PCA score scatter with optional group colouring, labels and T² ellipses.

    Parameters
    ----------
    pca_model:
        Fitted :class:`~macropy.analysis.modelling.PCAModel`.
    X:
        Feature matrix used in ``pca_model.fit(X)``.
    y:
        Optional label Series aligned with ``X``.  When supplied the scatter
        is coloured by group and a Hotelling T² confidence ellipse is drawn
        per group.  When ``None`` the scatter is coloured by country (level 0
        of the MultiIndex).
    labels:
        ``False`` — no point labels (default).
        ``True`` or ``"country"`` — annotate each point with its country code
        (level 0 of the sample MultiIndex).
        ``"year"`` — annotate with the year (level 1).
    confidence:
        Confidence level for the Hotelling T² ellipse (e.g. ``0.95``).
        Set to ``0`` to suppress the ellipse entirely.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    scores = pca_model.scores(X)
    sc1 = scores.iloc[:, 0].values
    sc2 = scores.iloc[:, 1].values if scores.shape[1] > 1 else np.zeros(len(sc1))

    if y is not None:
        group_labels = y.values
        unique_groups = list(dict.fromkeys(y.values))
    else:
        idx = X.index
        group_labels = (
            idx.get_level_values(0).values
            if isinstance(idx, pd.MultiIndex)
            else np.array([str(v) for v in idx])
        )
        unique_groups = sorted(set(group_labels))

    if labels is False or labels is None:
        point_labels = None
    elif labels is True or labels == "country":
        idx = X.index
        point_labels = (
            idx.get_level_values(0).values
            if isinstance(idx, pd.MultiIndex)
            else np.array([str(v) for v in idx])
        )
    elif labels == "year":
        idx = X.index
        point_labels = (
            idx.get_level_values(1).values
            if isinstance(idx, pd.MultiIndex) and idx.nlevels > 1
            else np.array([str(v) for v in idx])
        )
    else:
        point_labels = None

    fig, ax = make_figure(None, figsize or (10, 6))

    for i, grp in enumerate(unique_groups):
        mask = group_labels == grp
        color = PALETTE_CATEGORICAL[i % len(PALETTE_CATEGORICAL)]
        ax.scatter(
            sc1[mask],
            sc2[mask],
            label=str(grp),
            alpha=0.65,
            s=32,
            color=color,
            zorder=3,
        )
        if point_labels is not None:
            _label_points(ax, sc1[mask], sc2[mask], point_labels[mask])
        if confidence > 0:
            pts = np.column_stack([sc1[mask], sc2[mask]])
            _t2_ellipse(
                ax,
                pts,
                confidence=confidence,
                color=color,
                linestyle="--",
                linewidth=1.2,
            )

    ax.axhline(0, linewidth=0.6, color=COLOR_NEUTRAL)
    ax.axvline(0, linewidth=0.6, color=COLOR_NEUTRAL)
    ev = pca_model.explained_variance_ratio()
    ax.set_xlabel(f"PC1 ({ev[0]:.1%})")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%})" if len(ev) > 1 else "PC2")
    title = "PCA Scores" + (
        f" — {confidence:.0%} T² confidence ellipse" if confidence > 0 else ""
    )
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=max(1, len(unique_groups) // 6))
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_plsda_scores(
    plsda_model: "PLSDAModel",  # noqa: F821
    X: pd.DataFrame,
    y: pd.Series,
    labels: Union[bool, str] = False,
    confidence: float = 0.95,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """PLS-DA score scatter coloured by regime label with T² ellipses.

    Parameters
    ----------
    plsda_model:
        Fitted :class:`~macropy.analysis.modelling.PLSDAModel`.
    X:
        Feature matrix used in ``plsda_model.fit(X, y)``.
    y:
        Regime label Series aligned with ``X``.
    labels:
        ``False`` — no point labels (default).
        ``True`` or ``"country"`` — annotate each point with its country code.
        ``"year"`` — annotate with the year.
    confidence:
        Confidence level for the Hotelling T² ellipse per regime group.
        Set to ``0`` to suppress the ellipse.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from macropy.config.plots.config_base import COLOR_NEUTRAL  # noqa: PLC0415

    scores = plsda_model.scores(X)
    sc1 = scores.iloc[:, 0].values
    sc2 = scores.iloc[:, 1].values if scores.shape[1] > 1 else np.zeros(len(sc1))

    regime_color: Dict[str, str] = {
        "expansion": COLOR_POSITIVE,
        "recovery": "#82e0aa",
        "slowdown": "#f0b27a",
        "recession": COLOR_NEGATIVE,
        "unknown": COLOR_NEUTRAL,
    }

    if labels is False or labels is None:
        point_labels = None
    elif labels is True or labels == "country":
        idx = X.index
        point_labels = (
            idx.get_level_values(0).values
            if isinstance(idx, pd.MultiIndex)
            else np.array([str(v) for v in idx])
        )
    elif labels == "year":
        idx = X.index
        point_labels = (
            idx.get_level_values(1).values
            if isinstance(idx, pd.MultiIndex) and idx.nlevels > 1
            else np.array([str(v) for v in idx])
        )
    else:
        point_labels = None

    y_vals = y.values if hasattr(y, "values") else np.asarray(y)

    fig, ax = make_figure(None, figsize or (9, 6))
    for i, regime in enumerate(y.unique()):
        mask = y_vals == regime
        color = regime_color.get(
            str(regime), PALETTE_CATEGORICAL[i % len(PALETTE_CATEGORICAL)]
        )
        ax.scatter(
            sc1[mask],
            sc2[mask],
            label=str(regime),
            alpha=0.65,
            s=35,
            color=color,
            zorder=3,
        )
        if point_labels is not None:
            _label_points(ax, sc1[mask], sc2[mask], point_labels[mask])
        if confidence > 0:
            pts = np.column_stack([sc1[mask], sc2[mask]])
            _t2_ellipse(
                ax,
                pts,
                confidence=confidence,
                color=color,
                linestyle="--",
                linewidth=1.2,
            )

    ax.axhline(0, linewidth=0.6, color=COLOR_NEUTRAL)
    ax.axvline(0, linewidth=0.6, color=COLOR_NEUTRAL)
    ax.set_xlabel("LV1")
    ax.set_ylabel("LV2")
    title = "PLS-DA Scores" + (
        f" — {confidence:.0%} T² confidence ellipse" if confidence > 0 else ""
    )
    ax.set_title(title)
    ax.legend()
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_plsda_vip(
    plsda_model: "PLSDAModel",  # noqa: F821
    threshold: float = 1.0,
    top_n: Optional[int] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Horizontal bar chart of PLS-DA Variable Importance in Projection (VIP).

    Parameters
    ----------
    plsda_model:
        Fitted :class:`~macropy.analysis.modelling.PLSDAModel`.
    threshold:
        VIP threshold line drawn on the chart.  Variables above this line are
        considered important (chemometrics convention: VIP > 1).
    top_n:
        If set, show only the *top_n* variables by VIP score.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    vip = plsda_model.vip_scores().sort_values(ascending=True)
    if top_n is not None:
        vip = vip.tail(int(top_n))

    colors = [COLOR_POSITIVE if v > threshold else COLOR_NEUTRAL for v in vip.values]

    fig, ax = make_figure(None, figsize or (8, max(3, len(vip) * 0.45)))
    y_pos = np.arange(len(vip))
    ax.barh(y_pos, vip.values, color=colors, alpha=0.80, height=0.6)
    ax.axvline(
        threshold,
        color="black",
        linewidth=0.9,
        linestyle="--",
        label=f"VIP = {threshold}",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(vip.index), fontsize=9)
    ax.set_xlabel("VIP score")
    ax.set_title("PLS-DA Variable Importance in Projection")
    ax.legend(fontsize=8)
    apply_style(ax)
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_pca_cv(
    optimizer: "PCAOptimizer",  # noqa: F821
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Two-panel chart of PCA cross-validation results from a :class:`PCAOptimizer`.

    Parameters
    ----------
    optimizer:
        Fitted :class:`~macropy.analysis.modelling.PCAOptimizer`.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    res = optimizer.results_
    n_vals = res.index.values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize or (11, 4))

    ax1.errorbar(
        n_vals,
        res["q2_mean"],
        yerr=res["q2_std"],
        marker="o",
        color=PALETTE_CATEGORICAL[0],
        linewidth=1.8,
        capsize=4,
        label="Q²",
    )
    best_n = optimizer.best_n_components("q2")
    ax1.axvline(
        best_n,
        color=COLOR_POSITIVE,
        linewidth=1.0,
        linestyle=":",
        label=f"best n={best_n}",
    )
    ax1.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax1.set_xlabel("n_components")
    ax1.set_ylabel("Q²")
    ax1.set_title("PCA cross-validation — Q² (PRESS)")
    ax1.set_xticks(n_vals)
    ax1.legend(fontsize=8)
    apply_style(ax1)

    ax2.plot(
        n_vals,
        res["explained_var_mean"],
        marker="s",
        color=PALETTE_CATEGORICAL[2],
        linewidth=1.8,
    )
    ax2.axvline(
        best_n,
        color=COLOR_POSITIVE,
        linewidth=1.0,
        linestyle=":",
        label=f"best n={best_n}",
    )
    ax2.set_xlabel("n_components")
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_title("PCA training explained variance")
    ax2.set_xticks(n_vals)
    ax2.legend(fontsize=8)
    apply_style(ax2)

    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_plsda_cv(
    optimizer: "OptimizationResult",  # noqa: F821
    param_key: str = "param_estimator__n_components",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Figure:
    """Two-panel chart of PLS-DA cross-validation results from a :class:`ModelOptimizer`.

    Parameters
    ----------
    optimizer:
        :class:`~macropy.analysis.modelling.OptimizationResult` returned by
        :meth:`ModelOptimizer.fit`.
    param_key:
        Column in ``cv_results`` that holds the *n_components* candidates.
    figsize, save_path, show:
        Standard plot kwargs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    cv = optimizer.cv_results
    if param_key not in cv.columns:
        raise KeyError(
            f"'{param_key}' not found in cv_results. "
            f"Available columns: {list(cv.columns)}"
        )

    cv = cv.dropna(subset=[param_key])
    best_idx = cv.groupby(param_key)["mean_test_score"].idxmax().dropna()
    best_per_n = cv.loc[best_idx].sort_values(param_key)

    n_vals = best_per_n[param_key].values.astype(int)
    q2_mean = best_per_n["mean_test_score"].values
    q2_std = best_per_n["std_test_score"].values
    r2_train = best_per_n["mean_train_score"].values

    best_n = optimizer.best_n_components(param_key=param_key)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize or (11, 4))

    ax1.errorbar(
        n_vals,
        q2_mean,
        yerr=q2_std,
        marker="o",
        color=PALETTE_CATEGORICAL[0],
        linewidth=1.8,
        capsize=4,
        label="Q² (CV)",
    )
    ax1.axvline(
        best_n,
        color=COLOR_POSITIVE,
        linewidth=1.0,
        linestyle=":",
        label=f"elbow n={best_n}",
    )
    ax1.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax1.set_xlabel("n_components")
    ax1.set_ylabel("Q²")
    ax1.set_title("PLS-DA cross-validation — Q²")
    ax1.set_xticks(n_vals)
    ax1.legend(fontsize=8)
    apply_style(ax1)

    ax2.plot(
        n_vals,
        r2_train,
        marker="s",
        color=PALETTE_CATEGORICAL[2],
        linewidth=1.8,
        label="R² (train)",
    )
    ax2.plot(
        n_vals,
        q2_mean,
        marker="o",
        color=PALETTE_CATEGORICAL[0],
        linewidth=1.8,
        linestyle="--",
        label="Q² (CV)",
    )
    ax2.axvline(
        best_n,
        color=COLOR_POSITIVE,
        linewidth=1.0,
        linestyle=":",
        label=f"elbow n={best_n}",
    )
    ax2.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax2.set_xlabel("n_components")
    ax2.set_ylabel("R² / Q²")
    ax2.set_title("PLS-DA — training fit vs CV")
    ax2.set_xticks(n_vals)
    ax2.legend(fontsize=8)
    apply_style(ax2)

    fig.tight_layout()
    add_watermark(fig)
    save_or_show(fig, save_path, show)
    return fig


def plot_pca_summary(
    pca_model: "PCAModel",  # noqa: F821
    X: pd.DataFrame,
    target_variance: float = 0.90,
) -> "pd.io.formats.style.Styler":
    """Explained-variance bar table + top-feature summary.

    Parameters
    ----------
    pca_model:
        Fitted :class:`~macropy.analysis.modelling.PCAModel`.
    X:
        The feature matrix used to fit the model.
    target_variance:
        Cumulative variance threshold for the n-components printout.

    Returns
    -------
    pandas.io.formats.style.Styler
    """
    n = pca_model.n_components_for_variance(target=target_variance)
    print(f"Components for {target_variance:.0%} variance: {n}")
    for pc in (1, 2):
        top = pca_model.top_features(pc=pc, n=5)
        print(f"  PC{pc} top features: {list(top)}")
    ev = pca_model.explained_variance_table()
    return ev.style.bar(subset="explained", color="#1d7bbf").format("{:.3f}")


def plot_plsda_summary(
    plsda_model: "PLSDAModel",  # noqa: F821
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
) -> "pd.io.formats.style.Styler":
    """Cross-validation accuracy + styled VIP-score bar table.

    Parameters
    ----------
    plsda_model:
        Fitted :class:`~macropy.analysis.modelling.PLSDAModel`.
    X:
        Aligned feature matrix.
    y:
        Aligned regime label Series.
    cv:
        Number of cross-validation folds.

    Returns
    -------
    pandas.io.formats.style.Styler
    """
    cv_result = plsda_model.cross_val_accuracy(X, y, cv=cv)
    print(
        f"Cross-val accuracy ({cv}-fold): "
        f"{cv_result['mean_accuracy']:.1%} ± {cv_result['std_accuracy']:.1%}"
    )
    vip = plsda_model.vip_scores().sort_values(ascending=False).rename("VIP").to_frame()
    return vip.style.bar(subset="VIP", color="#1d7bbf").format("{:.3f}")
