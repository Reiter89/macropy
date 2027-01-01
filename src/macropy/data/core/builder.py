"""PanelBuilder — converts a tidy IMF DataFrame into the canonical MultiIndex panel.

The canonical panel has a ``(REF_AREA, TIME_PERIOD)`` MultiIndex and one column
per CONCEPT (indicator).  It is the single source of truth from which all
transformations and analyses derive their input.

Example
-------
>>> from macropy.data import ImfAnnualFetcher
>>> from macropy.data import PanelBuilder
>>> tidy = ImfAnnualFetcher().fetch(concepts=["NGDP_RPCH", "PCPIPCH"], ref_areas=["US", "DE"])
>>> panel = PanelBuilder().build(tidy)
>>> panel.loc["US"]          # time series for the US
>>> panel.loc[:, :, "NGDP_RPCH"]  # all countries, GDP growth
"""

from __future__ import annotations

from logging import getLogger as setup_logger

import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA
from macropy.data.core.periods import normalise_frequency, normalise_periods

__all__ = ["PanelBuilder"]

logger = setup_logger(__name__)

_CFG = PANEL_SCHEMA
_AREA = _CFG["area_col"]  # "REF_AREA"
_TIME = _CFG["time_col"]  # "TIME_PERIOD"
_CONCEPT = _CFG["concept_col"]  # "CONCEPT"
_VALUE = _CFG["value_col"]  # "value"


class PanelBuilder:
    """Convert a tidy (long) IMF DataFrame into a wide MultiIndex panel.

    The tidy DataFrame is expected to have at least the four columns defined
    in :data:`~macropy.config.analysis.config_schema.PANEL_SCHEMA`:
    ``REF_AREA``, ``TIME_PERIOD``, ``CONCEPT``, and ``value``.

    Parameters
    ----------
    sort:
        When ``True`` (default) the resulting MultiIndex is sorted by
        ``(REF_AREA, TIME_PERIOD)`` for predictable slicing behaviour.
    """

    def __init__(self, sort: bool = True, frequency: str = "A") -> None:
        self._sort = sort
        self._frequency = normalise_frequency(frequency)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, tidy: pd.DataFrame) -> pd.DataFrame:
        """Build the canonical MultiIndex panel from a tidy DataFrame.

        Parameters
        ----------
        tidy:
            Long-format DataFrame as returned by
            :meth:`~macropy.ImfAnnualFetcher.fetch`.

        Returns
        -------
        pandas.DataFrame
            Wide panel with a ``(REF_AREA, TIME_PERIOD)`` MultiIndex.
            Each column is one IMF indicator (CONCEPT code).
            ``TIME_PERIOD`` is cast to ``int`` (year number).

        Raises
        ------
        ValueError
            If any of the required columns are missing from *tidy*.
        """
        self._validate(tidy)

        # Wide format: already pivoted (no CONCEPT/value columns)
        if _CONCEPT not in tidy.columns:
            df = tidy.copy()
            for _meta in ("is_forecast",):
                if _meta in df.columns:
                    df = df.drop(columns=[_meta])
            df[_TIME] = normalise_periods(df[_TIME], self._frequency)
            panel = df.set_index([_AREA, _TIME])
            panel.index.names = [_AREA, _TIME]
            panel = panel.rename_axis(columns=None)
        else:
            # Long format: standard pivot path
            df = tidy[[_AREA, _TIME, _CONCEPT, _VALUE]].copy()
            df[_TIME] = normalise_periods(df[_TIME], self._frequency)
            panel = df.pivot_table(
                index=[_AREA, _TIME], columns=_CONCEPT, values=_VALUE, aggfunc="first"
            ).rename_axis(columns=None)

        if self._sort:
            panel = panel.sort_index()

        logger.info(
            "PanelBuilder: built panel with %d country-year rows, %d indicators.",
            len(panel),
            len(panel.columns),
        )
        return panel

    def build_from_multiple(self, tidys: list[pd.DataFrame]) -> pd.DataFrame:
        """Merge several tidy DataFrames (e.g. fetched in batches) into one panel.

        Parameters
        ----------
        tidys:
            List of tidy DataFrames returned by successive ``ImfAnnualFetcher.fetch``
            calls.  They may cover different concepts or country sets.

        Returns
        -------
        pandas.DataFrame
            Merged wide panel (union of all concepts and countries).
        """
        if not tidys:
            raise ValueError("'tidys' must not be empty.")
        # Wide DataFrames must be merged on keys, not concatenated
        is_wide = [_CONCEPT not in df.columns for df in tidys]
        if all(is_wide):
            result = tidys[0]
            for df in tidys[1:]:
                result = result.merge(
                    df, on=[_AREA, _TIME], how="outer", suffixes=("", "_dup")
                )
                # Drop duplicate columns from suffix collisions
                result = result[[c for c in result.columns if not c.endswith("_dup")]]
            return self.build(result)
        # Long format — concat and build
        combined = pd.concat(
            [df for df, wide in zip(tidys, is_wide, strict=False) if not wide],
            ignore_index=True,
        )
        return self.build(combined)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, tidy: pd.DataFrame) -> None:
        # Both wide and long require REF_AREA and TIME_PERIOD.
        # Long format additionally requires CONCEPT and value.
        required_always = [_AREA, _TIME]
        missing = [c for c in required_always if c not in tidy.columns]
        if missing:
            raise ValueError(f"Tidy DataFrame is missing columns: {missing}")
        # For long format, also require CONCEPT + value
        if _CONCEPT in tidy.columns and _VALUE not in tidy.columns:
            raise ValueError(f"Tidy DataFrame is missing columns: ['{_VALUE}']")
        if _VALUE in tidy.columns and _CONCEPT not in tidy.columns:
            raise ValueError(f"Tidy DataFrame is missing columns: ['{_CONCEPT}']")
        # Wide format: must have at least one indicator column beyond REF_AREA and TIME_PERIOD
        if _CONCEPT not in tidy.columns:
            extra = [c for c in tidy.columns if c not in (_AREA, _TIME, "is_forecast")]
            if not extra:
                raise ValueError("Wide-format DataFrame has no indicator columns.")
