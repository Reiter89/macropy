"""SummaryReport — cross-country KPI snapshot for a given year.

Produces a single table covering all requested countries and indicators for the
latest available year (or a user-specified year), with:

* **latest value** — the raw panel value
* **5-year change** — absolute difference vs 5 years prior
* **percentile rank** — position within the cross-section (0–100)
* **z-score** — how many σ from the cross-section mean

The result is a :class:`pandas.DataFrame` indexed by ``REF_AREA`` with a
two-level column MultiIndex ``(indicator, metric)``.

Example
-------
>>> from macropy.data import PanelStore
>>> from macropy.analysis import SummaryReport
>>>
>>> report = SummaryReport(store.full())
>>> table = report.build(year=2023, indicators=["NGDP_RPCH", "LUR", "GGXWDG_NGDP"])
>>> table.to_csv("imf_summary_2023.csv")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from macropy.config.config_economic_schema import PANEL_SCHEMA

__all__ = ["SummaryReport"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]
_DECIMAL = int(PANEL_SCHEMA["decimal_places"])


class SummaryReport:
    """Generate a cross-country KPI summary table.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    """

    def __init__(self, panel: pd.DataFrame) -> None:
        self._validate(panel)
        self._panel = panel

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        year: Optional[int] = None,
        indicators: Optional[Sequence[str]] = None,
        ref_areas: Optional[Sequence[str]] = None,
        lookback_years: int = 5,
    ) -> pd.DataFrame:
        """Build the KPI summary table.

        Parameters
        ----------
        year:
            Reference year for the snapshot.  Defaults to the latest year in
            the panel that has at least one non-null observation.
        indicators:
            Subset of CONCEPT columns to include.  Defaults to all numeric
            columns in the panel.
        ref_areas:
            Subset of countries to include.  Defaults to all countries.
        lookback_years:
            How many years back to compute the absolute change.

        Returns
        -------
        pandas.DataFrame
            Index: REF_AREA.  Columns: two-level MultiIndex
            ``(indicator, metric)`` where ``metric`` ∈
            ``{"value", "change_Ny", "pct_rank", "zscore"}``.
        """
        # Resolve defaults
        year = year or self._latest_year()
        panel = self._subset(self._panel, ref_areas)
        cols = self._resolve_indicators(panel, indicators)

        snap = self._snapshot(panel, year, cols)
        snap_prior = self._snapshot(panel, year - lookback_years, cols)

        frames: dict[str, pd.DataFrame] = {}
        frames["value"] = snap.round(_DECIMAL)
        frames[f"change_{lookback_years}y"] = (snap - snap_prior).round(_DECIMAL)
        frames["pct_rank"] = snap.rank(pct=True).mul(100).round(1)
        frames["zscore"] = snap.apply(
            lambda col: (
                ((col - col.mean()) / col.std()).round(3) if col.std() > 0 else col * 0
            )
        )

        result = pd.concat(frames, axis=1).swaplevel(axis=1).sort_index(axis=1)
        result.index.name = _AREA
        logger.info(
            "SummaryReport: year=%d, %d countries, %d indicators.",
            year,
            len(result),
            len(cols),
        )
        return result

    def latest_year(self) -> int:
        """The latest year in the panel that has at least one non-null value."""
        return self._latest_year()

    def available_years(self) -> list[int]:
        """All TIME_PERIOD values present in the panel."""
        return sorted(self._panel.index.get_level_values(1).unique())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _latest_year(self) -> int:
        years = sorted(self._panel.index.get_level_values(1).unique(), reverse=True)
        for yr in years:
            snap = self._panel.xs(yr, level=1)
            if snap.notna().any().any():
                return int(yr)
        return int(years[0])

    def _subset(
        self,
        panel: pd.DataFrame,
        ref_areas: Optional[Sequence[str]],
    ) -> pd.DataFrame:
        if ref_areas is None:
            return panel
        available = [c for c in ref_areas if c in panel.index.get_level_values(0)]
        return panel.loc[available]

    def _resolve_indicators(
        self,
        panel: pd.DataFrame,
        indicators: Optional[Sequence[str]],
    ) -> list[str]:
        all_cols = list(panel.select_dtypes(include="number").columns)
        if indicators is None:
            return all_cols
        return [c for c in indicators if c in all_cols]

    def _snapshot(
        self, panel: pd.DataFrame, year: int, cols: list[str]
    ) -> pd.DataFrame:
        """Cross-section for a single year; NaN-filled if year not present."""
        if year in panel.index.get_level_values(1):
            snap = panel.xs(year, level=1)[cols]
        else:
            countries = panel.index.get_level_values(0).unique()
            snap = pd.DataFrame(np.nan, index=countries, columns=cols)
            snap.index.name = _AREA
        return snap

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "SummaryReport expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
