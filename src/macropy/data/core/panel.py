"""PanelStore — canonical MultiIndex panel with a structured slicing API.

``PanelStore`` wraps the ``(REF_AREA, TIME_PERIOD)`` MultiIndex DataFrame and
exposes named access patterns used by all downstream transformations and
analyses.  It does not mutate data — all methods return views or copies.

Example
-------
>>> from macropy.data import PanelBuilder, PanelStore
>>> from macropy.data import ImfAnnualFetcher
>>>
>>> tidy = ImfAnnualFetcher().fetch(concepts=["NGDP_RPCH", "LUR"], ref_areas=["US", "DE"])
>>> store = PanelStore(PanelBuilder().build(tidy))
>>>
>>> store.country("US")                  # US time series
>>> store.group(["US", "DE"])            # subset panel for two countries
>>> store.snapshot(2023)                 # cross-section: all countries in 2023
>>> store.indicator("NGDP_RPCH")         # all countries, one indicator
>>> store.window(2000, 2023)             # all countries, 2000–2023
"""

from __future__ import annotations

from datetime import datetime
from logging import getLogger as setup_logger
from typing import List, Optional, Union, cast

import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA
from macropy.config.data.config_group_helpers import resolve_areas
from macropy.data.core.periods import normalise_frequency, normalise_period

__all__ = ["PanelStore"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


class PanelStore:
    """Wraps the canonical MultiIndex panel and exposes typed slicing methods.

    Parameters
    ----------
    panel:
        Wide DataFrame with a ``(REF_AREA, TIME_PERIOD)`` MultiIndex, as
        produced by :class:`~macropy.data.PanelBuilder`.

    Raises
    ------
    ValueError
        If *panel* does not have the expected two-level MultiIndex.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        projection_cutoff: Optional[Union[int, pd.Period]] = None,
        frequency: Optional[str] = None,
    ) -> None:
        self._validate(panel)
        self._panel = panel
        time_index = panel.index.get_level_values(1)
        inferred = (
            "Q"
            if isinstance(time_index, pd.PeriodIndex)
            and time_index.freqstr.startswith("Q")
            else "A"
        )
        self._frequency = normalise_frequency(frequency or inferred)
        # IMF convention: years > cutoff are projections.
        # Default: current_year − 1 (e.g. 2025 when running in 2026).
        if projection_cutoff is not None:
            self._projection_cutoff = normalise_period(
                projection_cutoff, self._frequency
            )
        elif self._frequency == "A":
            self._projection_cutoff = datetime.now().year - 1
        else:
            self._projection_cutoff = time_index.max()
        logger.debug(
            "PanelStore: %d country-year rows, %d indicators, years %s–%s.",
            len(panel),
            len(panel.columns),
            panel.index.get_level_values(1).min(),
            panel.index.get_level_values(1).max(),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def panel(self) -> pd.DataFrame:
        """The underlying MultiIndex DataFrame (read-only view)."""
        return self._panel

    @property
    def countries(self) -> list[str]:
        """Sorted list of REF_AREA codes present in the panel."""
        return sorted(self._panel.index.get_level_values(0).unique())

    @property
    def years(self) -> list[int]:
        """Sorted list of TIME_PERIOD values present in the panel."""
        periods = self._panel.index.get_level_values(1)
        if isinstance(periods, pd.PeriodIndex):
            return sorted(set(periods.year))
        return sorted(periods.unique())

    @property
    def periods(self) -> list[Union[int, pd.Period]]:
        """Sorted time periods present in the panel."""
        return sorted(self._panel.index.get_level_values(1).unique())

    @property
    def frequency(self) -> str:
        """Canonical panel frequency (``A`` or ``Q``)."""
        return self._frequency

    @property
    def indicators(self) -> list[str]:
        """List of CONCEPT columns present in the panel."""
        return list(self._panel.columns)

    @property
    def projection_cutoff(self) -> int | pd.Period:
        """Last period classified as a historical actual."""
        return self._projection_cutoff

    @property
    def actuals(self) -> pd.DataFrame:
        """Panel rows where TIME_PERIOD ≤ :attr:`projection_cutoff` (historical actuals).

        Use this sub-panel for all modelling tasks to avoid leaking IMF
        projection data into training/evaluation.
        """
        mask = self._panel.index.get_level_values(1) <= self._projection_cutoff
        return self._panel.loc[mask]

    @property
    def projections(self) -> pd.DataFrame:
        """Panel rows where TIME_PERIOD > :attr:`projection_cutoff` (IMF projections).

        Use this sub-panel as an out-of-sample benchmark to compare model
        predictions against the IMF's own forecasts.
        """
        mask = self._panel.index.get_level_values(1) > self._projection_cutoff
        return self._panel.loc[mask]

    # ------------------------------------------------------------------
    # Slicing API
    # ------------------------------------------------------------------

    def country(self, code: str) -> pd.DataFrame:
        """Time series for a single country.

        Parameters
        ----------
        code:
            IMF REF_AREA code (e.g. ``"US"``).

        Returns
        -------
        pandas.DataFrame
            Single-level index (TIME_PERIOD), columns = indicators.

        Raises
        ------
        KeyError
            If *code* is not in the panel.
        """
        if code not in self.countries:
            raise KeyError(
                f"Country '{code}' not found in panel. Available: {self.countries[:10]}…"
            )
        return cast(pd.DataFrame, self._panel.loc[code])

    def group(self, codes: Union[List[str], str]) -> pd.DataFrame:
        """Sub-panel for a list of countries or a named group.

        Parameters
        ----------
        codes:
            Either a list of REF_AREA codes or a group name from
            :data:`~macropy.config.data.config_groups.COUNTRY_GROUPS`
            (e.g. ``"G7"``).

        Returns
        -------
        pandas.DataFrame
            MultiIndex sub-panel limited to the requested countries.
        """
        codes = resolve_areas(codes)
        available = [c for c in codes if c in self.countries]
        missing = [c for c in codes if c not in self.countries]
        if missing:
            logger.warning(
                "PanelStore.group: countries not in panel (skipped): %s", missing
            )
        if not available:
            raise KeyError(f"None of the requested countries are in the panel: {codes}")
        return self._panel.loc[available]

    def actuals_group(self, codes: Union[List[str], str]) -> pd.DataFrame:
        """Sub-panel of **historical actuals** for a list of countries or a named group.

        Equivalent to :meth:`group` filtered to ``TIME_PERIOD ≤ projection_cutoff``.
        Use this for all modelling tasks to prevent IMF projection data from
        leaking into training, cross-validation, or regime detection.

        Parameters
        ----------
        codes:
            Either a list of REF_AREA codes or a group name (e.g. ``"G7"``).

        Returns
        -------
        pandas.DataFrame
            MultiIndex sub-panel limited to the requested countries and to
            historical years only.
        """
        grp = self.group(codes)
        mask = grp.index.get_level_values(1) <= self._projection_cutoff
        return grp.loc[mask]

    def snapshot(self, year: Union[int, str, pd.Period]) -> pd.DataFrame:
        """Cross-section: all countries for a single year.

        Parameters
        ----------
        year:
            The TIME_PERIOD value (integer year).

        Returns
        -------
        pandas.DataFrame
            Single-level index (REF_AREA), columns = indicators.

        Raises
        ------
        KeyError
            If *year* is not in the panel.
        """
        year = normalise_period(year, self._frequency)
        if year not in self.periods:
            raise KeyError(
                f"Year {year} not in panel. Available range: {self.years[0]}–{self.years[-1]}"
            )
        return cast(pd.DataFrame, self._panel.xs(year, level=1))

    def indicator(self, concept: str) -> pd.DataFrame:
        """All countries and years for a single indicator.

        Parameters
        ----------
        concept:
            CONCEPT code (e.g. ``"NGDP_RPCH"``).

        Returns
        -------
        pandas.DataFrame
            MultiIndex ``(REF_AREA, TIME_PERIOD)``, single column = concept.
        """
        if concept not in self.indicators:
            raise KeyError(
                f"Indicator '{concept}' not in panel. Available: {self.indicators}"
            )
        return self._panel[[concept]]

    def window(
        self,
        start: Union[int, str, pd.Period],
        end: Union[int, str, pd.Period],
    ) -> pd.DataFrame:
        """Sub-panel for a time window across all countries.

        Parameters
        ----------
        start:
            First year (inclusive).
        end:
            Last year (inclusive).

        Returns
        -------
        pandas.DataFrame
            MultiIndex panel limited to [start, end].
        """
        start = normalise_period(start, self._frequency)
        end = normalise_period(end, self._frequency)
        mask = (self._panel.index.get_level_values(1) >= start) & (
            self._panel.index.get_level_values(1) <= end
        )
        return self._panel.loc[mask]

    def full(self) -> pd.DataFrame:
        """Return the full canonical panel (all countries, all years, all indicators)."""
        return self._panel

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "PanelStore expects a DataFrame with a two-level MultiIndex "
                "(REF_AREA, TIME_PERIOD).  Use PanelBuilder.build() to create it."
            )
