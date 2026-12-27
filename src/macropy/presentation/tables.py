"""Styled economic tables, separate from graphical plot functions."""

from __future__ import annotations

from typing import Optional

import pandas as pd

__all__ = ["style_kpi_snapshot", "style_panelreg_summary"]


def style_panelreg_summary(
    result: "PanelRegResult",  # noqa: F821
    title: str = "Panel Regression",
) -> "pd.io.formats.style.Styler":
    """Return a styled coefficient table with model statistics in its caption."""
    coefficients = result.coefficients().round(4)
    return (
        coefficients.style.set_caption(
            f"{title} — R²: {result.r_squared():.4f} | N: {result.raw.nobs}"
        )
        .background_gradient(subset=["coef"], cmap="RdYlGn")
        .format("{:.4f}")
    )


def style_kpi_snapshot(
    panel: pd.DataFrame,
    year: Optional[int] = None,
    lookback_years: int = 5,
    cmap: str = "RdYlGn",
) -> "pd.io.formats.style.Styler":
    """Return a styled multi-indicator KPI snapshot for an economic panel."""
    from macropy.analysis.economic.summary import SummaryReport  # noqa: PLC0415

    kpi = SummaryReport(panel).build(year=year, lookback_years=lookback_years)
    return kpi.style.background_gradient(
        subset=pd.IndexSlice[:, (slice(None), "zscore")],
        cmap=cmap,
    ).format("{:.2f}")
