"""AnnualDataset — high-level facade combining fetch, build, and store.

:class:`AnnualDataset` is the single entry-point for macro analysis workflows.
It accepts a plain config dict, resolves group names to country lists,
fetches from the IMF SDMX API, builds the MultiIndex panel, and wraps
it in a :class:`PanelStore` — all in one constructor call.

The resulting object can be passed directly to all analysis, transformation,
and modelling classes.

Config dict keys
----------------
groups : str | list[str]
    One or more country group names, aliases, ISO-2 codes, or comma-separated
    strings.  All are resolved via :func:`~macropy.config.data.config_group_helpers.resolve_areas`.
    Examples: ``"G7"``, ``["EU_CORE", "WORLD"]``, ``"US,DE,FR"``.

indicators : str | list[str], default ``"default"``
    Which indicators to fetch:

    * ``"default"`` — the non-redundant 20-variable set in :data:`IMF_DEFAULT_INDICATORS`
    * ``"all"``  — every indicator in :data:`IMF_ALL_INDICATORS`
    * a list of CONCEPT codes, e.g. ``["NGDP_RPCH", "PCPIPCH"]``

start : str, default ``"1990"``
    First year to include (e.g. ``"1980"``).

end : str | None, default ``None``
    Last year to include.  ``None`` returns the full available range
    (including IMF short-term projections).

cache_name : str | None, default ``None``
    When set, the panel is saved to :class:`~macropy.data.LocalCache`
    under this name after a successful fetch.  Set to a non-None value to
    enable offline re-use.

Example
-------
>>> from macropy.data import AnnualDataset
>>> from macropy.analysis import SummaryReport, RegimeDetector
>>>
>>> ds = AnnualDataset({
...     "groups": ["EU_CORE", "WORLD"],
...     "start": "1990",
... })
>>>
>>> report = SummaryReport(ds.store.group("EU_CORE"))
>>> table = report.build(year=2023, indicators=["NGDP_RPCH", "LUR"])
>>>
>>> regime = RegimeDetector(ds.store.country("DE"))
>>> phases = regime.detect("NGDP_RPCH")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union, cast

import pandas as pd

from macropy.config.data.config_group_helpers import resolve_areas
from macropy.config.data.fetchers.imf.config_imf_annual import (
    IMF_ALL_INDICATORS,
    IMF_DEFAULT_INDICATORS,
)
from macropy.data.core.builder import PanelBuilder
from macropy.data.core.panel import PanelStore
from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher
from macropy.data.storage.cache import LocalCache

__all__ = ["AnnualDataset"]

logger = setup_logger(__name__)


class AnnualDataset:
    """Fetch, build, and wrap IMF data in a single step.

    Parameters
    ----------
    config : dict
        See module docstring for the full key reference.
    fetcher : ImfAnnualFetcher | None
        Inject a custom or mock :class:`ImfAnnualFetcher`.  When ``None`` a default
        instance is created.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        fetcher: Optional[ImfAnnualFetcher] = None,
        cache: Optional[LocalCache] = None,
    ) -> None:
        self._config = dict(config)
        self._fetcher = fetcher or ImfAnnualFetcher()

        # Resolve indicators
        raw_indicators = config.get("indicators", "default")
        self._indicators: List[str] = self._resolve_indicators(raw_indicators)

        # Resolve country list (one or more groups / aliases / codes)
        raw_groups = config.get("groups", [])
        if isinstance(raw_groups, str):
            raw_groups = [raw_groups]
        seen: dict = {}
        for g in raw_groups:
            for code in resolve_areas(g):
                seen[code] = None
        self._countries: List[str] = list(seen)

        start = str(config.get("start", "1990"))
        end: Optional[str] = config.get("end") or None
        if end is not None:
            end = str(end)
        use_source_cache = bool(
            config.get("use_source_cache", config.get("source_cache", False))
        )
        refresh_source_cache = bool(config.get("refresh_source_cache", False))

        logger.info(
            "AnnualDataset: fetching %d indicators for %d countries (%s–%s).",
            len(self._indicators),
            len(self._countries),
            start,
            end or "latest",
        )

        cache = cache or LocalCache()
        if (
            use_source_cache
            and not refresh_source_cache
            and cache.exists_source(
                source_name=self._fetcher.source_name,
                ref_areas=self._countries,
                concepts=self._indicators,
                start_period=start,
                end_period=end,
                frequency="A",
            )
        ):
            self._raw = cache.load_source(
                source_name=self._fetcher.source_name,
                ref_areas=self._countries,
                concepts=self._indicators,
                start_period=start,
                end_period=end,
                frequency="A",
            )
            logger.info("AnnualDataset: loaded IMF source panel from cache.")
        else:
            if use_source_cache and getattr(cache, "read_only", False):
                raise FileNotFoundError(
                    "Annual IMF series are missing from the indicator database. "
                    "Update IMF annual data in the Data tab first."
                )
            self._raw = self._fetcher.fetch(
                concepts=self._indicators,
                ref_areas=self._countries,
                start_period=start,
                end_period=end,
            )
            if use_source_cache:
                cache.save_source(
                    self._raw,
                    source_name=self._fetcher.source_name,
                    ref_areas=self._countries,
                    concepts=self._indicators,
                    start_period=start,
                    end_period=end,
                    frequency="A",
                )

        self._panel: pd.DataFrame = PanelBuilder().build(self._raw)
        self._store: PanelStore = PanelStore(self._panel)
        self._source_panels: Dict[str, pd.DataFrame] = {}
        self._full_panel: Optional[pd.DataFrame] = None

        cache_name = config.get("cache_name")
        if cache_name:
            LocalCache().save(self._panel, name=str(cache_name), overwrite=True)
            logger.info("AnnualDataset: panel cached as %r.", cache_name)

        logger.info(
            "AnnualDataset ready: %d countries, years %s–%s.",
            len(self._store.countries),
            self._store.years[0] if self._store.years else "?",
            self._store.years[-1] if self._store.years else "?",
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def raw(self) -> pd.DataFrame:
        """Wide DataFrame as returned by :class:`ImfAnnualFetcher`.

        Columns: ``REF_AREA``, ``TIME_PERIOD``, one column per CONCEPT code,
        and ``is_forecast`` (bool — True for IMF projection years).
        """
        return self._raw

    @property
    def panel(self) -> pd.DataFrame:
        """MultiIndex panel ``(REF_AREA, TIME_PERIOD)`` × ``CONCEPT``."""
        return self._panel

    @property
    def store(self) -> PanelStore:
        """Typed-slicing wrapper around :attr:`panel`.

        Use ``store.group("G7")``, ``store.country("DE")``,
        ``store.snapshot(2023)``, etc.
        """
        return self._store

    @property
    def countries(self) -> List[str]:
        """ISO-2 country codes actually present in the fetched data."""
        return list(self._store.countries)

    @property
    def indicators(self) -> List[str]:
        """CONCEPT codes actually requested."""
        return list(self._indicators)

    @property
    def years(self) -> List[int]:
        """Calendar years present in the panel."""
        return list(self._store.years)

    @property
    def projection_cutoff(self) -> int:
        """Last year classified as a historical actual (years beyond this are projections)."""
        cutoff = self._store.projection_cutoff
        return cutoff.year if isinstance(cutoff, pd.Period) else cutoff

    @property
    def actuals(self) -> pd.DataFrame:
        """Panel subset limited to historical actuals (TIME_PERIOD ≤ :attr:`projection_cutoff`).

        Use this for all modelling tasks to prevent IMF projection data from
        leaking into training or cross-validation.
        """
        return self._store.actuals

    @property
    def projections(self) -> pd.DataFrame:
        """Panel subset limited to IMF projections (TIME_PERIOD > :attr:`projection_cutoff`).

        Use this as an out-of-sample benchmark to compare your model's
        output against the IMF's own forecasts.
        """
        return self._store.projections

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def register_source_panels(
        self,
        source_panels: Dict[str, pd.DataFrame],
        full_panel: Optional[pd.DataFrame] = None,
    ) -> None:
        """Register datasource panels for ``describe()``.

        ``AnnualFetcher`` calls this after fetching and merging the
        datasource-level panels.  Standalone ``AnnualDataset`` instances keep the
        original IMF-only summary.
        """
        self._source_panels = dict(source_panels)
        self._full_panel = full_panel

    @property
    def summary(self) -> pd.DataFrame:
        """Machine-readable summary for each loaded data source."""
        if self._source_panels:
            records = [
                self._panel_summary_record(source_name, panel)
                for source_name, panel in self._source_panels.items()
            ]
            if self._full_panel is not None:
                records.append(self._panel_summary_record("FULL", self._full_panel))
            return pd.DataFrame.from_records(records)

        return pd.DataFrame.from_records(
            [self._panel_summary_record("IMF", self.panel)]
        )

    def describe(self, as_frame: bool = False) -> Optional[pd.DataFrame]:
        """Print or return a summary of the dataset."""
        summary = self.summary
        if as_frame:
            return summary

        print("AnnualDataset")
        for _, row in summary.iterrows():
            self._print_summary_record(cast(Mapping[str, Any], row.to_dict()))
        return None

    @classmethod
    def _print_panel_summary(cls, name: str, panel: pd.DataFrame) -> None:
        cls._print_summary_record(cls._panel_summary_record(name, panel))

    @classmethod
    def _panel_summary_record(cls, name: str, panel: pd.DataFrame) -> Dict[str, Any]:
        indicators = cls._indicator_columns(panel)
        countries = cls._extract_countries(panel)
        years = cls._years(panel)
        return {
            "source": name,
            "indicator_count": len(indicators),
            "indicators": indicators,
            "country_count": len(countries),
            "countries": countries,
            "year_start": years[0] if years else None,
            "year_end": years[-1] if years else None,
            "year_count": len(years),
            "rows": int(panel.shape[0]),
            "columns": int(panel.shape[1]),
        }

    @staticmethod
    def _print_summary_record(record: Mapping[str, Any]) -> None:
        year_start = record["year_start"] if record["year_start"] is not None else "?"
        year_end = record["year_end"] if record["year_end"] is not None else "?"
        print(
            f"\n{record['source']}\n"
            f"  Indicators ({record['indicator_count']}): {record['indicators']}\n"
            f"  Countries : {record['country_count']}\n"
            f"  Years     : {year_start}-{year_end} ({record['year_count']} years)\n"
            f"  Panel size: {record['rows']:,} rows x {record['columns']} cols"
        )

    @staticmethod
    def _indicator_columns(panel: pd.DataFrame) -> List[str]:
        return [
            str(c)
            for c in panel.columns
            if c not in {"REF_AREA", "TIME_PERIOD", "is_forecast"}
        ]

    @staticmethod
    def _extract_countries(panel: pd.DataFrame) -> List[str]:
        if isinstance(panel.index, pd.MultiIndex) and "REF_AREA" in panel.index.names:
            country_values = pd.Series(panel.index.get_level_values("REF_AREA"))
        elif "REF_AREA" in panel.columns:
            country_values = panel["REF_AREA"]
        else:
            return []
        return sorted(str(v) for v in country_values.dropna().unique())

    @staticmethod
    def _years(panel: pd.DataFrame) -> List[int]:
        if (
            isinstance(panel.index, pd.MultiIndex)
            and "TIME_PERIOD" in panel.index.names
        ):
            values = pd.Series(panel.index.get_level_values("TIME_PERIOD"))
        elif "TIME_PERIOD" in panel.columns:
            values = panel["TIME_PERIOD"]
        else:
            return []

        years = pd.to_numeric(values, errors="coerce").dropna()
        if years.empty:
            return []
        return sorted(years.astype(int).unique().tolist())

    def validate(self) -> Dict[str, Any]:
        """Return a dict with coverage statistics useful for sanity-checking.

        Checks what fraction of (country × indicator × year) cells are non-null,
        so you can spot indicators with poor country coverage before modelling.

        Returns
        -------
        dict with keys:
            ``total_cells``, ``non_null``, ``fill_rate``,
            ``coverage_per_indicator`` (Series), ``coverage_per_country`` (Series).
        """
        total = self.panel.size
        non_null = int(self.panel.notna().sum().sum())
        per_indicator = (self.panel.notna().mean() * 100).round(1).rename("coverage_%")
        per_country = (
            self.panel.notna()
            .groupby(level="REF_AREA")
            .mean()
            .mean(axis=1)
            .mul(100)
            .round(1)
            .rename("coverage_%")
        )
        return {
            "total_cells": total,
            "non_null": non_null,
            "fill_rate": round(non_null / total * 100, 1) if total else 0.0,
            "coverage_per_indicator": per_indicator,
            "coverage_per_country": per_country,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, name: str, overwrite: bool = False) -> None:
        """Save the panel to the local Parquet cache.

        Parameters
        ----------
        name :
            Cache key (file stem, no extension).
        overwrite :
            Replace an existing cache entry when ``True``.
        """
        LocalCache().save(self._panel, name=name, overwrite=overwrite)
        logger.info("AnnualDataset saved to cache as %r.", name)

    @classmethod
    def from_cache(cls, name: str) -> "AnnualDataset":
        """Restore a :class:`AnnualDataset` from the local Parquet cache.

        The fetcher is not invoked — the panel is loaded directly.  The
        returned object has the full ``panel`` / ``store`` API but ``raw``
        is reconstructed by melting the panel back to long form.

        Parameters
        ----------
        name :
            Cache key used in a previous :meth:`save` call.
        """
        panel = LocalCache().load(name)
        obj = object.__new__(cls)
        obj._config = {"cache_name": name}
        obj._fetcher = None  # type: ignore[assignment]
        obj._panel = panel
        obj._store = PanelStore(panel)
        obj._indicators = list(panel.columns)
        obj._countries = list(obj._store.countries)
        obj._source_panels = {}
        obj._full_panel = None

        # Reconstruct tidy raw from panel for API completeness
        raw = (
            panel.stack(future_stack=True)
            .reset_index()
            .rename(columns={0: "value", "level_2": "CONCEPT"})
        )
        raw["concept_label"] = (
            raw["CONCEPT"].map(IMF_ALL_INDICATORS).fillna(raw["CONCEPT"])
        )
        obj._raw = raw

        logger.info("AnnualDataset loaded from cache %r.", name)
        return obj

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_indicators(spec: Union[str, Sequence[str]]) -> List[str]:
        """Expand ``"default"`` / ``"all"`` shorthands to explicit code lists."""
        if isinstance(spec, str):
            if spec.lower() == "default":
                return list(IMF_DEFAULT_INDICATORS.keys())
            if spec.lower() == "all":
                return list(IMF_ALL_INDICATORS.keys())
            # treat as a single code
            return [spec]
        return list(spec)
