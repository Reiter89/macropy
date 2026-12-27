"""BaseFetcher — abstract interface for macroeconomic data source connectors.

All concrete fetchers implement this interface.
The output contract is a *tidy* long-form DataFrame with three mandatory
columns that ``PanelBuilder.build()`` can consume directly:

- ``REF_AREA``   — ISO 2-letter country code (or IMF area code)
- ``TIME_PERIOD`` — integer year
- One or more concept columns (e.g. ``NGDP_RPCH``, ``PCPIPCH``)

Example
-------
>>> from macropy.data.core.base_fetcher import BaseFetcher, SourceRegistry
>>> from macropy.data import ImfAnnualFetcher, PanelBuilder
>>> imf_df = ImfAnnualFetcher().fetch(["NGDP_RPCH"], ["US", "DE"])
>>> panel  = PanelBuilder.build_from_multiple([imf_df])
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from logging import getLogger as setup_logger
from typing import Any, List, Optional

import pandas as pd

from macropy.data.core.periods import normalise_frequency, normalise_periods

__all__ = ["BaseFetcher", "SourceRegistry"]

logger = setup_logger(__name__)

# Required columns in every tidy DataFrame returned by a fetcher.
_REQUIRED_COLS = {"REF_AREA", "TIME_PERIOD"}
_METADATA_COLS = {"REF_AREA", "TIME_PERIOD", "is_forecast"}


class BaseFetcher(ABC):
    """Abstract base class for macroeconomic data fetchers.

    Sub-classes must implement :meth:`fetch` and :attr:`source_name`.

    The returned DataFrame must satisfy the *tidy contract*:

    * One row per (country, year) observation.
    * ``REF_AREA`` column: ISO 2-letter / IMF area code string.
    * ``TIME_PERIOD`` column: integer year.
    * All remaining columns are numeric concept series.
    * NaN for missing values — never sentinel strings.

    Optional helpers :meth:`validate_output` and :meth:`normalise_area_codes`
    are provided for use inside ``fetch()`` implementations.
    """

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Short identifier for this data source, e.g. ``"IMF"`` or ``"WDI"``."""
        ...

    @property
    def source_config(self) -> Any:
        """Optional static metadata object for this data source."""
        return None

    @abstractmethod
    def fetch(
        self,
        concepts: List[str],
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch indicator data and return a tidy long-form DataFrame.

        Parameters
        ----------
        concepts:
            List of indicator codes to fetch (source-specific, e.g.
            ``["NGDP_RPCH", "PCPIPCH"]`` for IMF or
            ``["NY.GDP.MKTP.CD"]`` for World Bank WDI).
        ref_areas:
            List of ISO country codes.  ``None`` fetches all available
            countries.
        start_period:
            First year as a string, e.g. ``"2000"``.  ``None`` uses the
            source default.
        end_period:
            Last year.  ``None`` uses the source default.

        Returns
        -------
        pandas.DataFrame
            Tidy DataFrame with at minimum ``REF_AREA`` and ``TIME_PERIOD``
            columns plus one column per concept.
        """
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def validate_output(self, df: pd.DataFrame, frequency: str = "A") -> None:
        """Raise ``ValueError`` if *df* does not satisfy the tidy contract.

        Called at the end of ``fetch()`` implementations as a sanity check.
        """
        missing = _REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(
                f"{self.source_name}: fetch() output is missing required columns "
                f"{sorted(missing)}. Found: {list(df.columns)}"
            )
        if df["REF_AREA"].isna().any():
            raise ValueError(
                f"{self.source_name}: REF_AREA column contains NaN values."
            )
        if df["TIME_PERIOD"].isna().any():
            raise ValueError(
                f"{self.source_name}: TIME_PERIOD column contains NaN values."
            )
        frequency = normalise_frequency(frequency)
        try:
            normalise_periods(df["TIME_PERIOD"], frequency)
        except ValueError as exc:
            expected = (
                "integer-like calendar years"
                if frequency == "A"
                else f"valid {frequency} periods"
            )
            raise ValueError(
                f"{self.source_name}: TIME_PERIOD must contain {expected}."
            ) from exc
        if not df.empty and df.duplicated(["REF_AREA", "TIME_PERIOD"]).any():
            dupes = df.loc[
                df.duplicated(["REF_AREA", "TIME_PERIOD"], keep=False),
                ["REF_AREA", "TIME_PERIOD"],
            ].head(5)
            raise ValueError(
                f"{self.source_name}: duplicate REF_AREA/TIME_PERIOD rows found: "
                f"{dupes.to_dict(orient='records')}"
            )
        concept_cols = [c for c in df.columns if c not in _METADATA_COLS]
        non_numeric = [
            c
            for c in concept_cols
            if not df.empty and not pd.api.types.is_numeric_dtype(df[c])
        ]
        if non_numeric:
            raise ValueError(
                f"{self.source_name}: concept columns must be numeric. "
                f"Non-numeric columns: {non_numeric}"
            )
        logger.debug(
            "%s: validated output — %d rows, areas=%d, years=%d.",
            self.source_name,
            len(df),
            df["REF_AREA"].nunique(),
            df["TIME_PERIOD"].nunique(),
        )

    @staticmethod
    def normalise_area_codes(df: pd.DataFrame, col: str = "REF_AREA") -> pd.DataFrame:
        """Upper-case and strip whitespace from area codes in *col*."""
        df = df.copy()
        df[col] = df[col].str.strip().str.upper()
        return df

    def __repr__(self) -> str:
        return f"{type(self).__name__}(source='{self.source_name}')"


# ---------------------------------------------------------------------------
# Source registry — lightweight service locator for multi-source workflows
# ---------------------------------------------------------------------------


class SourceRegistry:
    """Registry mapping source names to ``BaseFetcher`` instances.

    Enables multi-source pipelines to be wired up by name:

    Example
    -------
    >>> from macropy.data.core.base_fetcher import SourceRegistry
    >>> from macropy.data import ImfAnnualFetcher
    >>>
    >>> reg = SourceRegistry()
    >>> reg.register(ImfAnnualFetcher())
    >>> print(reg.available)    # ['IMF']
    >>> fetcher = reg["IMF"]
    """

    def __init__(self) -> None:
        self._registry: dict[str, BaseFetcher] = {}

    def register(self, fetcher: BaseFetcher) -> None:
        """Register *fetcher* under its ``source_name``."""
        self._registry[fetcher.source_name] = fetcher
        logger.debug("SourceRegistry: registered '%s'.", fetcher.source_name)

    def __getitem__(self, source_name: str) -> BaseFetcher:
        if source_name not in self._registry:
            raise KeyError(
                f"Source '{source_name}' not registered. "
                f"Available: {self.available}"
            )
        return self._registry[source_name]

    @property
    def available(self) -> list[str]:
        """Sorted list of registered source names."""
        return sorted(self._registry)

    def __repr__(self) -> str:
        return f"SourceRegistry(sources={self.available})"
