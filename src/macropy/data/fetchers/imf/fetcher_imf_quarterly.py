"""Generic IMF SDMX 3.0 fetcher for quarterly topical dataflows."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from logging import getLogger as setup_logger
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from macropy.config.data.config_group_helpers import resolve_areas
from macropy.config.data.fetchers.imf.config_imf_areas import IMF_ISO2_TO_ISO3
from macropy.config.data.fetchers.imf.config_imf_quarterly import (
    IMF_QUARTERLY_AGENCY,
    IMF_QUARTERLY_AREA_BATCH_SIZE,
    IMF_QUARTERLY_BASE_URL,
    IMF_QUARTERLY_REQUEST_DELAY,
    IMF_QUARTERLY_RETRIES,
    IMF_QUARTERLY_SDMX21_BASE_URL,
    IMF_QUARTERLY_SERIES,
    IMF_QUARTERLY_SOURCE_CONFIG,
)
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.http import rate_limited_get
from macropy.data.core.periods import normalise_period

__all__ = ["ImfQuarterlyFetcher"]

logger = setup_logger(__name__)


class ImfQuarterlyFetcher(BaseFetcher):
    """Fetch configured quarterly series from multiple IMF topical flows."""

    def __init__(
        self,
        timeout: int = 120,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._timeout = timeout
        self._progress_callback = progress_callback
        self._retrieved_at: Optional[datetime] = None
        self._query_provenance: List[Dict[str, Any]] = []
        self._query_errors: List[Dict[str, Any]] = []

    def set_progress_callback(
        self, progress_callback: Callable[[str], None] | None
    ) -> None:
        """Replace the optional callback used for live fetch progress."""
        self._progress_callback = progress_callback

    @property
    def source_name(self) -> str:
        return "IMF_QUARTERLY"

    @property
    def source_config(self):
        """Static source capability metadata for this fetcher."""
        return IMF_QUARTERLY_SOURCE_CONFIG

    @property
    def indicators(self) -> Dict[str, Dict[str, Any]]:
        return {key: dict(value) for key, value in IMF_QUARTERLY_SERIES.items()}

    @property
    def retrieved_at(self) -> Optional[datetime]:
        """UTC timestamp of the most recent completed fetch."""
        return self._retrieved_at

    @property
    def query_provenance(self) -> List[Dict[str, Any]]:
        """Metadata for successful API queries in the most recent fetch."""
        return [dict(item) for item in self._query_provenance]

    @property
    def query_errors(self) -> List[Dict[str, Any]]:
        """Per-concept and per-area API failures from the latest fetch."""
        return [dict(item) for item in self._query_errors]

    def fetch(
        self,
        concepts: Sequence[str],
        ref_areas: Optional[Sequence[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = "Q",
    ) -> pd.DataFrame:
        if (frequency or "Q").upper() != "Q":
            raise ValueError("ImfQuarterlyFetcher only returns quarterly observations.")
        if not concepts:
            raise ValueError("'concepts' must not be empty.")
        areas = resolve_areas(list(ref_areas or []))
        if not areas:
            raise ValueError("'ref_areas' must not be empty.")
        unknown = [c for c in concepts if c not in IMF_QUARTERLY_SERIES]
        if unknown:
            raise ValueError(f"Unknown quarterly IMF concepts: {unknown}")

        self._query_provenance = []
        self._query_errors = []
        frames = []
        for concept_number, concept in enumerate(concepts, start=1):
            if self._progress_callback is not None:
                self._progress_callback(
                    f"IMF · Quarterly · indicator {concept_number}/{len(concepts)} · {concept}"
                )
            try:
                frames.append(self._fetch_one(concept, areas, start_period, end_period))
            except Exception as exc:  # noqa: BLE001
                logger.warning("IMF %s query failed: %s", concept, exc)
                self._query_errors.append(
                    {
                        "source": self.source_name,
                        "dataset": IMF_QUARTERLY_SERIES[concept]["flow"],
                        "concepts": [concept],
                        "areas": list(areas),
                        "frequency": "Q",
                        "status": "error",
                        "error": str(exc),
                    }
                )
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", *concepts])
        result = frames[0]
        for frame in frames[1:]:
            result = result.merge(frame, on=["REF_AREA", "TIME_PERIOD"], how="outer")
        result = result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)
        self.validate_output(result, frequency="Q")
        self._retrieved_at = datetime.now(timezone.utc)
        return result

    def _fetch_one(
        self,
        concept: str,
        areas: Sequence[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        import requests

        spec = IMF_QUARTERLY_SERIES[concept]
        start = normalise_period(start_period, "Q") if start_period else None
        end = normalise_period(end_period, "Q") if end_period else None
        requested_iso3 = {
            IMF_ISO2_TO_ISO3[area]: area for area in areas if area in IMF_ISO2_TO_ISO3
        }
        unit_by_area = spec.get("unit_by_area", {})
        if spec.get("global"):
            area_groups = [("", ["G001"])]
        elif unit_by_area:
            areas_by_unit: Dict[str, List[str]] = {}
            unmapped_areas: List[str] = []
            for provider_area in requested_iso3:
                unit = unit_by_area.get(provider_area)
                if unit:
                    areas_by_unit.setdefault(str(unit), []).append(provider_area)
                else:
                    unmapped_areas.append(provider_area)
                    logger.info(
                        "IMF %s/%s is not mapped to a provider unit for %s.",
                        spec["flow"],
                        concept,
                        provider_area,
                    )
            if unmapped_areas:
                self._query_provenance.append(
                    {
                        "source": self.source_name,
                        "agency": spec.get("agency", IMF_QUARTERLY_AGENCY),
                        "flow": spec["flow"],
                        "concepts": [concept],
                        "areas": [requested_iso3[area] for area in unmapped_areas],
                        "provider_areas": unmapped_areas,
                        "request_key": "not_applicable_missing_unit",
                        "request_url": "",
                        "frequency": "Q",
                        "output_frequency": "Q",
                        "status": "no_data",
                        "reason": "No provider unit is configured for these areas.",
                        "retrieved_at": datetime.now(timezone.utc),
                    }
                )
            area_groups = list(areas_by_unit.items())
        else:
            area_groups = [("", list(requested_iso3))]
        rows: List[Dict[str, Any]] = []
        use_sdmx21 = spec.get("api_version") == "2.1"
        request_client = requests.Session()
        # The IMF endpoint is directly reachable in this workspace; its
        # inherited 127.0.0.1 proxy is unavailable for both API versions.
        request_client.trust_env = False
        total_areas = sum(len(group_areas) for _unit, group_areas in area_groups)
        completed_areas = 0
        for unit, grouped_areas in area_groups:
            chunks = [
                grouped_areas[index : index + IMF_QUARTERLY_AREA_BATCH_SIZE]
                for index in range(0, len(grouped_areas), IMF_QUARTERLY_AREA_BATCH_SIZE)
            ]
            for chunk_number, area_chunk in enumerate(chunks, start=1):
                if self._progress_callback is not None:
                    self._progress_callback(
                        f"IMF · Quarterly · {concept} · "
                        f"areas {completed_areas + 1}–"
                        f"{completed_areas + len(area_chunk)}/{total_areas} "
                        f"(batch {chunk_number}/{len(chunks)})"
                    )
                area_selector = "+".join(area_chunk)
                key = str(spec["key"]).format(area=area_selector, unit=unit)
                agency = spec.get("agency", IMF_QUARTERLY_AGENCY)
                if use_sdmx21:
                    version = spec.get("flow_version", "latest")
                    url = (
                        f"{IMF_QUARTERLY_SDMX21_BASE_URL}/data/"
                        f"{agency},{spec['flow']},{version}/{key}"
                    )
                else:
                    url = (
                        f"{IMF_QUARTERLY_BASE_URL}/data/dataflow/"
                        f"{agency}/{spec['flow']}/+/{key}"
                    )
                params: Dict[str, str] = {}
                if start_period:
                    params["startPeriod"] = str(start_period)
                if end_period:
                    params["endPeriod"] = str(end_period)
                try:
                    response = rate_limited_get(
                        request_client,
                        "imf",
                        url,
                        params=params,
                        timeout=self._timeout,
                        min_interval=IMF_QUARTERLY_REQUEST_DELAY,
                        retries=IMF_QUARTERLY_RETRIES,
                        logger_override=logger,
                    )
                    response.raise_for_status()
                    provider_series_metadata: List[Dict[str, Any]] = []
                    if use_sdmx21:
                        _observations, provider_series_metadata = (
                            self._parse_sdmx21_xml(response.content)
                        )
                        area_observations = self._parse_sdmx21_area_observations(
                            response.content,
                            default_area=area_chunk[0]
                            if len(area_chunk) == 1
                            else None,
                        )
                    else:
                        payload = response.json()
                        area_observations = self._parse_area_observations(
                            payload,
                            default_area=area_chunk[0]
                            if len(area_chunk) == 1
                            else None,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "IMF %s/%s query failed for %d areas: %s",
                        spec["flow"],
                        concept,
                        len(area_chunk),
                        exc,
                    )
                    self._query_errors.append(
                        {
                            "source": self.source_name,
                            "agency": spec.get("agency", IMF_QUARTERLY_AGENCY),
                            "dataset": spec["flow"],
                            "concepts": [concept],
                            "areas": list(area_chunk),
                            "request_key": key,
                            "request_url": url,
                            "params": dict(params),
                            "frequency": "Q",
                            "output_frequency": "Q",
                            "status": "error",
                            "error": str(exc),
                        }
                    )
                    completed_areas += len(area_chunk)
                    continue
                self._query_provenance.append(
                    {
                        "source": self.source_name,
                        "agency": spec.get("agency", IMF_QUARTERLY_AGENCY),
                        "flow": spec["flow"],
                        "concepts": [concept],
                        "areas": list(area_chunk),
                        "request_key": key,
                        "request_url": response.url,
                        "params": dict(params),
                        "provider_unit": unit or spec.get("unit"),
                        "provider_api_version": spec.get("api_version", "3.0"),
                        "provider_series_metadata": provider_series_metadata,
                        "frequency": "Q",
                        "output_frequency": "Q",
                        "aggregation": "native",
                        "seasonal_adjustment": spec.get("seasonal_adjustment"),
                        "processing": spec.get("processing"),
                        "response_date": response.headers.get("Date"),
                        "retrieved_at": datetime.now(timezone.utc),
                    }
                )
                for provider_area, period, value in area_observations:
                    if start is not None and period < start:
                        continue
                    if end is not None and period > end:
                        continue
                    target = (
                        provider_area
                        if spec.get("global")
                        else requested_iso3.get(provider_area, provider_area)
                    )
                    rows.append(
                        {"REF_AREA": target, "TIME_PERIOD": period, concept: value}
                    )
                completed_areas += len(area_chunk)
        request_client.close()
        return pd.DataFrame(rows, columns=["REF_AREA", "TIME_PERIOD", concept])

    @staticmethod
    def _parse_sdmx21_xml(
        content: bytes,
    ) -> tuple[List[tuple[pd.Period, float]], List[Dict[str, Any]]]:
        """Parse IMF SDMX 2.1 stock data and retain provider series attributes."""
        root = ET.fromstring(content)
        observations: List[tuple[pd.Period, float]] = []
        series_metadata: List[Dict[str, Any]] = []
        dimension_names = {"COUNTRY", "SECTOR", "INDICATOR", "FREQUENCY"}
        for series in root.iter():
            if not series.tag.endswith("Series"):
                continue
            dimensions = {
                name: series.attrib[name]
                for name in dimension_names
                if name in series.attrib
            }
            attributes = {
                name: value
                for name, value in series.attrib.items()
                if name not in dimension_names
            }
            observation_attributes: set[tuple[tuple[str, str], ...]] = set()
            for observation in series:
                if not observation.tag.endswith("Obs"):
                    continue
                try:
                    period = normalise_period(observation.attrib["TIME_PERIOD"], "Q")
                    value = float(observation.attrib["OBS_VALUE"])
                except (KeyError, TypeError, ValueError):
                    continue
                observations.append((period, value))
                observation_attributes.add(
                    tuple(
                        sorted(
                            (name, item)
                            for name, item in observation.attrib.items()
                            if name not in {"TIME_PERIOD", "OBS_VALUE"}
                        )
                    )
                )
            if dimensions or attributes:
                series_metadata.append(
                    {
                        "dimensions": dimensions,
                        "attributes": attributes,
                        "observation_attributes": [
                            dict(items) for items in sorted(observation_attributes)
                        ],
                    }
                )
        return observations, series_metadata

    @staticmethod
    def _parse_sdmx21_area_observations(
        content: bytes, *, default_area: str | None = None
    ) -> List[tuple[str, pd.Period, float]]:
        """Parse SDMX 2.1 observations while retaining each series area."""
        root = ET.fromstring(content)
        result: List[tuple[str, pd.Period, float]] = []
        for series in root.iter():
            if not series.tag.endswith("Series"):
                continue
            area = series.attrib.get("COUNTRY") or series.attrib.get("REF_AREA")
            area = area or default_area
            if area is None:
                raise ValueError("SDMX 2.1 response omitted the area dimension.")
            for observation in series:
                if not observation.tag.endswith("Obs"):
                    continue
                try:
                    period = normalise_period(observation.attrib["TIME_PERIOD"], "Q")
                    value = float(observation.attrib["OBS_VALUE"])
                except (KeyError, TypeError, ValueError):
                    continue
                result.append((area, period, value))
        return result

    @staticmethod
    def _parse_area_observations(
        payload: Dict[str, Any], *, default_area: str | None = None
    ) -> List[tuple[str, pd.Period, float]]:
        """Parse SDMX JSON and retain the area key for each series."""
        data = payload.get("data", payload)
        datasets = data.get("dataSets", [])
        structures = data.get("structures") or (
            [payload["structure"]] if payload.get("structure") else []
        )
        if not datasets or not structures:
            return []
        dimensions = structures[0].get("dimensions", {})
        series_dimensions = dimensions.get("series", [])
        observation_dimensions = dimensions.get("observation", [])
        area_index = next(
            (
                index
                for index, dimension in enumerate(series_dimensions)
                if dimension.get("id") in {"REF_AREA", "COUNTRY", "COUNTRY_ID"}
            ),
            None,
        )
        if area_index is None and default_area is None:
            raise ValueError("SDMX response omitted the series area dimension.")
        area_values = (
            series_dimensions[area_index].get("values", [])
            if area_index is not None
            else []
        )
        time_dimension = next(
            (
                dimension
                for dimension in observation_dimensions
                if dimension.get("id") in {"TIME_PERIOD", "TIME"}
            ),
            observation_dimensions[0] if observation_dimensions else None,
        )
        if time_dimension is None:
            return []
        time_values = time_dimension.get("values", [])
        result: List[tuple[str, pd.Period, float]] = []
        for series_key, series_data in datasets[0].get("series", {}).items():
            key_parts = series_key.split(":")
            if area_index is None:
                area = default_area
            else:
                try:
                    area = str(area_values[int(key_parts[area_index])]["id"])
                except (IndexError, KeyError, TypeError, ValueError):
                    continue
            for position, observation in series_data.get("observations", {}).items():
                try:
                    period = normalise_period(time_values[int(position)]["value"], "Q")
                    value = float(observation[0])
                except (IndexError, KeyError, TypeError, ValueError):
                    continue
                result.append((str(area), period, value))
        return result

    @staticmethod
    def _parse_observations(payload: Dict[str, Any]) -> List[tuple[pd.Period, float]]:
        """Parse all observations from an SDMX-JSON 2/3 response."""
        data = payload.get("data", payload)
        datasets = data.get("dataSets", [])
        structures = data.get("structures") or (
            [payload["structure"]] if payload.get("structure") else []
        )
        if not datasets or not structures:
            return []
        observation_dims = structures[0].get("dimensions", {}).get("observation", [])
        if not observation_dims:
            return []
        time_dimension = next(
            (
                dim
                for dim in observation_dims
                if dim.get("id") in {"TIME_PERIOD", "TIME"}
            ),
            observation_dims[0],
        )
        time_values = time_dimension.get("values", [])
        result: List[tuple[pd.Period, float]] = []
        for series in datasets[0].get("series", {}).values():
            for position, observation in series.get("observations", {}).items():
                try:
                    period = normalise_period(time_values[int(position)]["value"], "Q")
                    value = float(observation[0])
                except (IndexError, KeyError, TypeError, ValueError):
                    continue
                result.append((period, value))
        return result
