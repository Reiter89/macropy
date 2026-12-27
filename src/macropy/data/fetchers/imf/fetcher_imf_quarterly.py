"""Generic IMF SDMX 3.0 fetcher for quarterly topical dataflows."""

from __future__ import annotations

from datetime import datetime, timezone
from logging import getLogger as setup_logger
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from macropy.config.data.fetchers.imf.config_imf_quarterly import (
    IMF_QUARTERLY_AGENCY,
    IMF_QUARTERLY_BASE_URL,
    IMF_QUARTERLY_SERIES,
    IMF_QUARTERLY_SOURCE_CONFIG,
)
from macropy.config.data.config_group_helpers import resolve_areas
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.periods import normalise_period
from macropy.config.data.fetchers.imf.config_imf_areas import IMF_ISO2_TO_ISO3

__all__ = ["ImfQuarterlyFetcher"]

logger = setup_logger(__name__)


class ImfQuarterlyFetcher(BaseFetcher):
    """Fetch configured quarterly series from multiple IMF topical flows."""

    def __init__(self, timeout: int = 120) -> None:
        self._timeout = timeout
        self._retrieved_at: Optional[datetime] = None
        self._query_provenance: List[Dict[str, Any]] = []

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
        frames = [
            self._fetch_one(concept, areas, start_period, end_period)
            for concept in concepts
        ]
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
        query_areas = ["G001"] if spec.get("global") else list(requested_iso3)
        rows: List[Dict[str, Any]] = []
        for area in query_areas:
            key = str(spec["key"]).format(area=area)
            url = (
                f"{IMF_QUARTERLY_BASE_URL}/data/dataflow/"
                f"{spec.get('agency', IMF_QUARTERLY_AGENCY)}/{spec['flow']}/+/{key}"
            )
            params: Dict[str, str] = {}
            if start_period:
                params["startPeriod"] = str(start_period)
            if end_period:
                params["endPeriod"] = str(end_period)
            try:
                response = requests.get(url, params=params, timeout=self._timeout)
                response.raise_for_status()
                observations = self._parse_observations(response.json())
            except Exception as exc:  # noqa: BLE001
                logger.warning("IMF %s/%s query failed: %s", spec["flow"], concept, exc)
                continue
            self._query_provenance.append(
                {
                    "source": self.source_name,
                    "agency": spec.get("agency", IMF_QUARTERLY_AGENCY),
                    "flow": spec["flow"],
                    "concept": concept,
                    "area": area,
                    "frequency": "Q",
                    "seasonal_adjustment": spec.get("seasonal_adjustment"),
                    "processing": spec.get("processing"),
                    "response_date": response.headers.get("Date"),
                    "retrieved_at": datetime.now(timezone.utc),
                }
            )
            targets = (
                list(areas) if spec.get("global") else [requested_iso3.get(area, area)]
            )
            for period, value in observations:
                if start is not None and period < start:
                    continue
                if end is not None and period > end:
                    continue
                for target in targets:
                    rows.append(
                        {"REF_AREA": target, "TIME_PERIOD": period, concept: value}
                    )
        return pd.DataFrame(rows, columns=["REF_AREA", "TIME_PERIOD", concept])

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
