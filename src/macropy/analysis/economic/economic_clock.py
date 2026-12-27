"""EconomicClock — classify and chart the 2D growth-inflation phase position.

The economic clock places each (country, year) observation in one of four
quadrants on a growth-gap / inflation-gap plane:

+-----------------+------------------------------------------------+
| Quadrant        | Condition                                      |
+=================+================================================+
| ``expansion``   | growth above threshold AND inflation normal    |
+-----------------+------------------------------------------------+
| ``overheating`` | growth above threshold AND inflation high      |
+-----------------+------------------------------------------------+
| ``stagflation`` | growth at/below threshold AND inflation high   |
+-----------------+------------------------------------------------+
| ``recession``   | growth at/below threshold AND inflation normal |
+-----------------+------------------------------------------------+
| ``deflation``   | growth at/below threshold AND inflation low    |
+-----------------+------------------------------------------------+
| ``recovery``    | growth above threshold AND inflation low       |
+-----------------+------------------------------------------------+
| ``unknown``     | one or both indicators missing                 |
+-----------------+------------------------------------------------+

The output DataFrame is compatible with ``plot_economic_clock`` and can be
joined back to the original panel on the ``(REF_AREA, TIME_PERIOD)`` index.

Example
-------
>>> from macropy.analysis.economic.economic_clock import EconomicClock
>>> clock = EconomicClock(panel)
>>> df = clock.classify()
>>> df.columns
Index(['growth_gap', 'inflation_gap', 'quadrant'])
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, Optional

import pandas as pd

from macropy.analysis.economic.frequency import (
    ANALYSIS_DEFAULTS,
    infer_panel_frequency,
)
from macropy.config.analysis.config_analysis import (
    REGIME_THRESHOLDS,
)
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["EconomicClock"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

# Quadrant label constants.
EXPANSION = "expansion"
OVERHEATING = "overheating"
STAGFLATION = "stagflation"
RECESSION = "recession"
DEFLATION = "deflation"
RECOVERY = "recovery"
UNKNOWN = "unknown"


class EconomicClock:
    """Position each (country, year) in the 2D growth-inflation quadrant space.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    growth_col:
        Column name for the growth indicator (default: ``CLOCK_INDICATORS[0]``,
        i.e. ``"NGDP_RPCH"``).
    inflation_col:
        Column name for the inflation indicator (default: ``CLOCK_INDICATORS[1]``,
        i.e. ``"PCPIPCH"``).
    thresholds:
        Dict overriding any subset of the default ``REGIME_THRESHOLDS``.
        Keys: ``"growth_threshold"``, ``"inflation_low"``, ``"inflation_high"``.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        growth_col: Optional[str] = None,
        inflation_col: Optional[str] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self._frequency = infer_panel_frequency(panel)
        defaults = ANALYSIS_DEFAULTS[self._frequency]
        self._growth_col = growth_col or defaults["growth_col"]
        self._inflation_col = inflation_col or defaults["inflation_col"]
        self._thresholds: Dict[str, float] = {**REGIME_THRESHOLDS, **(thresholds or {})}
        self._validate(panel)
        self._panel = panel

    @property
    def frequency(self) -> str:
        """Inferred panel frequency (``A`` or ``Q``)."""
        return self._frequency

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self) -> pd.DataFrame:
        """Return a DataFrame with quadrant labels for every observation.

        Returns
        -------
        pandas.DataFrame
            Index: ``(REF_AREA, TIME_PERIOD)`` MultiIndex.
            Columns:

            * ``growth_gap``  — value of ``growth_col`` (raw or detrended).
            * ``inflation_gap`` — value of ``inflation_col``.
            * ``quadrant``    — one of the seven label constants above.
        """
        g_thr = self._thresholds["growth_threshold"]
        inf_low = self._thresholds["inflation_low"]
        inf_high = self._thresholds["inflation_high"]

        growth = self._panel[self._growth_col].rename("growth_gap")
        inflation = self._panel[self._inflation_col].rename("inflation_gap")

        result = pd.concat([growth, inflation], axis=1)
        result["quadrant"] = result.apply(
            lambda row: self._label_row(
                row["growth_gap"], row["inflation_gap"], g_thr, inf_low, inf_high
            ),
            axis=1,
        )
        return result

    def summary(self) -> pd.DataFrame:
        """Return a frequency table: rows=quadrant, columns=country.

        Returns
        -------
        pandas.DataFrame
            Count of (country, year) observations in each quadrant per country.
        """
        df = self.classify()
        return (
            df["quadrant"]
            .unstack(level=0)
            .apply(lambda col: col.value_counts())
            .fillna(0)
            .astype(int)
        )

    def trajectory(self, country: str) -> pd.DataFrame:
        """Return the clock positions for a single country, sorted by year.

        Parameters
        ----------
        country:
            IMF REF_AREA code (e.g. ``"US"``, ``"DE"``).

        Returns
        -------
        pandas.DataFrame
            Same columns as ``classify()``, index = ``TIME_PERIOD``, sorted
            ascending.
        """
        df = self.classify()
        try:
            return df.xs(country, level=0).sort_index()
        except KeyError as exc:
            raise KeyError(f"Country '{country}' not found in panel.") from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _label_row(
        growth: float,
        inflation: float,
        g_thr: float,
        inf_low: float,
        inf_high: float,
    ) -> str:
        if pd.isna(growth) or pd.isna(inflation):
            return UNKNOWN
        expanding = growth > g_thr
        inf_above = inflation > inf_high
        inf_below = inflation < inf_low
        if expanding:
            if inf_above:
                return OVERHEATING
            if inf_below:
                return RECOVERY
            return EXPANSION
        else:
            if inf_above:
                return STAGFLATION
            if inf_below:
                return DEFLATION
            return RECESSION

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "EconomicClock expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        for col in (self._growth_col, self._inflation_col):
            if col not in panel.columns:
                raise ValueError(
                    f"Column '{col}' not found in panel. "
                    f"Available: {list(panel.columns)}"
                )
