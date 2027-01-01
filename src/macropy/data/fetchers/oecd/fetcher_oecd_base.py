"""Shared OECD request, provenance, and SDMX response mechanics."""

from __future__ import annotations

import datetime as _dt
from logging import getLogger as setup_logger
from typing import Callable, Dict, List, Mapping, Optional

import pandas as pd

from macropy.config.data.fetchers.oecd.config_oecd_annual import (
    OECD_DEFAULT_MEASURES,
    OECD_RATE_KEY_SUFFIX,
)
from macropy.config.data.fetchers.oecd.config_oecd_areas import (
    ISO2_TO_ISO3,
    ISO3_TO_ISO2,
    OECD_AREAS,
)
from macropy.config.data.fetchers.oecd.config_oecd_common import (
    OECD_DEFAULT_OUT_CONCEPTS,
    OECD_FINMARK_FLOW,
    OECD_MEASURE_OUT,
    OECD_REQUEST_DELAY,
    OECD_RETRY,
    OECD_SDMX_BASE,
    OECD_SOURCE_CONFIG,
    OECD_TIMEOUT,
)
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.http import rate_limited_get
from macropy.data.core.periods import normalise_period, normalise_periods

__all__ = ["OecdFetcherBase"]

logger = setup_logger(__name__)


class OecdFetcherBase(BaseFetcher):
    """Shared request, validation, and parsing mechanics for OECD fetchers.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.  Default 90.
    retry:
        Number of retries on transient HTTP errors.  Default 2.
    """

    def __init__(
        self,
        timeout: int = OECD_TIMEOUT,
        retry: int = OECD_RETRY,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._timeout = timeout
        self._retry = retry
        self._progress_callback = progress_callback
        self._query_provenance: List[Dict[str, object]] = []
        self._query_errors: List[Dict[str, object]] = []
        logger.info("OECD provider fetcher initialised.")

    def set_progress_callback(
        self, progress_callback: Callable[[str], None] | None
    ) -> None:
        """Replace the optional callback used for live fetch progress."""
        self._progress_callback = progress_callback

    def _report_progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(f"OECD · {message}")

    @property
    def query_provenance(self) -> List[Dict[str, object]]:
        """Successful query keys and source choices from the latest fetch."""
        return [dict(item) for item in self._query_provenance]

    @property
    def query_errors(self) -> List[Dict[str, object]]:
        """Per-dataflow request and parse failures from the latest fetch."""
        return [dict(item) for item in self._query_errors]

    def _record_query_error(
        self,
        *,
        flow: str,
        key: str,
        concepts: List[str],
        areas: List[str],
        frequency: str,
        params: Mapping[str, object],
        error: object,
        request_url: str = "",
    ) -> None:
        self._query_errors.append(
            {
                "source": self.source_name,
                "dataset": flow,
                "concepts": list(concepts),
                "areas": list(areas),
                "request_key": key,
                "request_url": request_url,
                "frequency": frequency,
                "status": "error",
                "error": str(error),
                "params": dict(params),
                "retrieved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
        )

    def _retry_each_area(self, fetch_method, areas, *args, **kwargs):
        """Retry a failed batched flow by area, retaining successful areas."""
        if len(areas) < 2:
            return None
        frames = [fetch_method([area], *args, **kwargs) for area in areas]
        successful = [frame for frame in frames if not frame.empty]
        if not successful:
            return frames[0].iloc[0:0].copy()
        result = pd.concat(successful, ignore_index=True, sort=False)
        keys = [column for column in ("REF_AREA", "TIME_PERIOD") if column in result]
        if keys:
            result = result.drop_duplicates(keys, keep="last").sort_values(keys)
        return result.reset_index(drop=True)

    def _record_provenance(
        self,
        response,
        *,
        flow: str,
        key: str,
        concepts: List[str],
        areas: List[str],
        frequency: str,
        params: Mapping[str, object],
        aggregation: str = "native",
        output_frequency: str | None = None,
    ) -> None:
        self._query_provenance.append(
            {
                "source": self.source_name,
                "dataset": flow,
                "concepts": list(concepts),
                "areas": list(areas),
                "request_key": key,
                "request_url": response.url,
                "frequency": frequency,
                "output_frequency": output_frequency or frequency,
                "aggregation": aggregation,
                "params": dict(params),
                "response_date": response.headers.get("Date"),
                "retrieved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
        )

    @property
    def source_name(self) -> str:
        return "OECD"

    @property
    def source_config(self):
        return OECD_SOURCE_CONFIG

    def fetch(
        self,
        concepts: Optional[List[str]] = None,
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch configured OECD indicators at annual or quarterly frequency.

        Parameters
        ----------
        concepts:
            Optional output concepts to retain. ``None`` returns the configured
            OECD output set.
        ref_areas:
            ISO-2 country codes.  OECD countries receive nominal rates;
            non-OECD countries receive ``REAL_YIELD_LT`` from DataMapper.
        start_period:
            First year as a string (e.g. ``"1990"``).
        end_period:
            Last year.  ``None`` fetches up to the latest available.

        Returns
        -------
        pandas.DataFrame
            Tidy DataFrame: ``REF_AREA``, ``TIME_PERIOD``,
            ``GOV_BOND_YIELD_LT``, ``MONEY_MARKET_RATE``,
            and ``REAL_YIELD_LT`` (non-OECD only).
        """
        areas = [a.upper() for a in (ref_areas or [])]
        if not areas:
            logger.warning("OECD fetcher: no ref_areas specified; returning empty.")
            empty_concepts = self.source_config.output_concepts or tuple(
                OECD_DEFAULT_OUT_CONCEPTS
            )
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", *empty_concepts])

        output_frequency = (frequency or "A").upper()
        self._query_provenance = []
        self._query_errors = []
        if output_frequency not in {"A", "Q"}:
            raise ValueError("OECD fetch frequency must be annual or quarterly.")
        oecd_areas = [a for a in areas if a in OECD_AREAS]
        non_oecd_areas = [a for a in areas if a not in OECD_AREAS]

        requested = set(concepts or OECD_DEFAULT_OUT_CONCEPTS)
        self._report_progress(
            f"{output_frequency} · {len(requested)} indicator(s) · {len(areas)} area(s)"
        )
        result = self._fetch_frequency_datasets(
            frequency=output_frequency,
            areas=areas,
            oecd_areas=oecd_areas,
            non_oecd_areas=non_oecd_areas,
            requested=requested,
            start_period=start_period,
            end_period=end_period,
        )

        result = result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)
        if concepts:
            keep = ["REF_AREA", "TIME_PERIOD"] + [
                c for c in concepts if c in result.columns
            ]
            result = result[keep]
        self.validate_output(result, frequency=output_frequency)
        logger.info(
            "OECD fetcher: %d rows, %d countries, columns=%s.",
            len(result),
            result["REF_AREA"].nunique(),
            sorted(c for c in result.columns if c not in {"REF_AREA", "TIME_PERIOD"}),
        )
        return result

    def _fetch_frequency_datasets(
        self,
        *,
        frequency: str,
        areas: List[str],
        oecd_areas: List[str],
        non_oecd_areas: List[str],
        requested: set[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch one frequency's configured dataflows in a concrete adapter."""
        raise NotImplementedError

    @staticmethod
    def _merge_frames(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        """Outer-merge two source frames while preserving empty-frame semantics."""
        if left.empty:
            return right
        if right.empty:
            return left
        return left.merge(right, on=["REF_AREA", "TIME_PERIOD"], how="outer")

    # ------------------------------------------------------------------
    # OECD DF_FINMARK fetch
    # ------------------------------------------------------------------

    def _fetch_oecd_rates(
        self,
        areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
        frequency: str = "A",
    ) -> pd.DataFrame:
        """Fetch IRLT + IR3TIB from OECD DF_FINMARK.

        Uses ``lastNObservations`` instead of ``startPeriod`` to avoid an
        OECD API quirk where multi-country / multi-measure requests are
        truncated to a single observation when ``startPeriod`` is set.
        The result is post-filtered to ``start_period`` in Python.
        """
        import requests as _requests

        out_cols = [OECD_MEASURE_OUT[measure] for measure in OECD_DEFAULT_MEASURES]
        _empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD"] + out_cols)

        if not areas:
            return _empty

        iso3_areas = [ISO2_TO_ISO3[a] for a in areas if a in ISO2_TO_ISO3]
        if not iso3_areas:
            logger.warning("OECD fetcher: no ISO-3 mapping for areas %s.", areas)
            return _empty

        area_key = "+".join(iso3_areas)
        meas_key = "+".join(OECD_DEFAULT_MEASURES)
        url = (
            f"{OECD_SDMX_BASE}/data/{OECD_FINMARK_FLOW}"
            f"/{area_key}.{frequency}.{meas_key}{OECD_RATE_KEY_SUFFIX}"
        )

        # Compute lastNObservations to cover the requested history.
        # Using lastNObservations instead of startPeriod avoids OECD API
        # truncation with multi-country + multi-measure queries.
        params: Dict = {}
        query_start = start_period
        query_end = end_period
        if frequency == "Q":
            if start_period:
                period = normalise_period(start_period, "Q")
                query_start = f"{period.year}-Q{period.quarter}"
            if end_period:
                period = normalise_period(end_period, "Q")
                query_end = f"{period.year}-Q{period.quarter}"
        if start_period and not end_period:
            if frequency == "Q":
                start_q = normalise_period(start_period, "Q")
                n_obs = pd.Period.now("Q").ordinal - start_q.ordinal + 5
            else:
                n_obs = _dt.date.today().year - int(start_period) + 5
            params["lastNObservations"] = str(n_obs)
        else:
            if start_period:
                params["startPeriod"] = query_start
            if end_period:
                params["endPeriod"] = query_end

        logger.debug("OECD fetcher: GET %s params=%s", url[:120], params)
        try:
            resp = rate_limited_get(
                _requests,
                "oecd",
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
                min_interval=OECD_REQUEST_DELAY,
                retries=self._retry,
                logger_override=logger,
            )
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_rates, areas, start_period, end_period, frequency
            )
            if fallback is not None:
                return fallback
            logger.error("OECD fetcher: request error — %s", exc)
            self._record_query_error(
                flow=OECD_FINMARK_FLOW,
                key=f"{area_key}.{frequency}.{meas_key}......",
                concepts=out_cols,
                areas=areas,
                frequency=frequency,
                params=params,
                error=exc,
            )
            return _empty

        if resp.status_code != 200:
            fallback = self._retry_each_area(
                self._fetch_oecd_rates, areas, start_period, end_period, frequency
            )
            if fallback is not None:
                return fallback
            logger.error("OECD fetcher: HTTP %d.", resp.status_code)
            self._record_query_error(
                flow=OECD_FINMARK_FLOW,
                key=f"{area_key}.{frequency}.{meas_key}......",
                concepts=out_cols,
                areas=areas,
                frequency=frequency,
                params=params,
                error=f"HTTP {resp.status_code}",
                request_url=resp.url,
            )
            return _empty

        try:
            rows = self._parse_oecd_response(resp.json())
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_rates, areas, start_period, end_period, frequency
            )
            if fallback is not None:
                return fallback
            logger.error("OECD fetcher: parse error — %s", exc)
            self._record_query_error(
                flow=OECD_FINMARK_FLOW,
                key=f"{area_key}.{frequency}.{meas_key}......",
                concepts=out_cols,
                areas=areas,
                frequency=frequency,
                params=params,
                error=exc,
                request_url=resp.url,
            )
            return _empty

        self._record_provenance(
            resp,
            flow=OECD_FINMARK_FLOW,
            key=f"{area_key}.{frequency}.{meas_key}......",
            concepts=out_cols,
            areas=areas,
            frequency=frequency,
            params=params,
            aggregation=("mean" if frequency == "Q" else "native"),
        )

        if not rows:
            logger.warning("OECD fetcher: response parsed but no rows.")
            return _empty

        df = pd.DataFrame(rows)
        df["TIME_PERIOD"] = normalise_periods(df["TIME_PERIOD"], frequency)
        for col in out_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Post-filter: lastNObservations may include years before start_period
        if start_period:
            start = normalise_period(start_period, frequency)
            df = df[df["TIME_PERIOD"] >= start]
        if end_period:
            end = normalise_period(end_period, frequency)
            df = df[df["TIME_PERIOD"] <= end]

        return (
            df.reindex(columns=["REF_AREA", "TIME_PERIOD", *out_cols])
            .sort_values(["REF_AREA", "TIME_PERIOD"])
            .reset_index(drop=True)
        )

    def _parse_oecd_response(
        self, payload: dict, *, measure_out: Optional[Dict[str, str]] = None
    ) -> List[Dict]:
        """Parse SDMX 2.1 compact JSON from OECD DF_FINMARK.

        Series are keyed by colon-separated dimension-value indices
        (e.g. ``"3:0:1:0:0:0:0:0:0"``).  Observations are keyed by the
        TIME_PERIOD index.
        """
        from collections import defaultdict

        if "data" in payload and "dataSets" not in payload:
            payload = payload["data"]
        rows: List[Dict] = []
        struct = payload.get("structure", {})
        series_dims = struct.get("dimensions", {}).get("series", [])
        obs_dim_list = struct.get("dimensions", {}).get("observation", [])
        if not series_dims or not obs_dim_list:
            return rows

        def _dim_pos(name: str) -> int:
            return next((i for i, d in enumerate(series_dims) if d["id"] == name), -1)

        area_pos = _dim_pos("REF_AREA")
        meas_pos = _dim_pos("MEASURE")
        if area_pos < 0 or meas_pos < 0:
            logger.warning("OECD fetcher: REF_AREA or MEASURE dim not found.")
            return rows

        area_values = [v["id"] for v in series_dims[area_pos].get("values", [])]
        meas_values = [v["id"] for v in series_dims[meas_pos].get("values", [])]
        time_values = [v["id"] for v in obs_dim_list[0].get("values", [])]

        measure_mapping = measure_out or OECD_MEASURE_OUT
        out_cols = list(measure_mapping.values())
        grouped: Dict = defaultdict(dict)

        datasets = payload.get("dataSets", [])
        series_data = datasets[0].get("series", {}) if datasets else {}

        for key, sdata in series_data.items():
            parts = key.split(":")
            try:
                area3 = area_values[int(parts[area_pos])]
                oecd_m = meas_values[int(parts[meas_pos])]
            except (IndexError, ValueError):
                continue

            area2 = ISO3_TO_ISO2.get(area3, area3)
            col_name = measure_mapping.get(oecd_m)
            if col_name is None:
                continue

            for t_str, obs in sdata.get("observations", {}).items():
                try:
                    year = time_values[int(t_str)]
                except (IndexError, ValueError):
                    continue
                grouped[(area2, year)][col_name] = obs[0] if obs else None

        for (area2, year), vals in grouped.items():
            row: Dict = {"REF_AREA": area2, "TIME_PERIOD": year}
            for col in out_cols:
                row[col] = vals.get(col)
            rows.append(row)

        return rows

    # ------------------------------------------------------------------
    # IMF DataMapper supplement (non-OECD countries only)
    # ------------------------------------------------------------------
