"""Quarterly OECD fetcher and SDMX dataflow implementations."""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

import pandas as pd

from macropy.config.data.fetchers.oecd.config_oecd_areas import (
    ISO2_TO_ISO3,
    ISO3_TO_ISO2,
    OECD_AREAS,
)
from macropy.config.data.fetchers.oecd.config_oecd_common import (
    OECD_FINMARK_FLOW,
    OECD_MEASURE_OUT,
    OECD_QUARTERLY_SOURCE_CONFIG,
    OECD_REQUEST_DELAY,
    OECD_SDMX_BASE,
)
from macropy.config.data.fetchers.oecd.config_oecd_quarterly import (
    OECD_AHPI_DEFAULT_CONCEPTS,
    OECD_AHPI_FLOW,
    OECD_AHPI_MEASURE_OUT,
    OECD_CLI_FLOW,
    OECD_CLI_KEY_SUFFIX,
    OECD_CLI_MEASURES,
    OECD_HOURLY_EARNINGS_FLOW,
    OECD_HOURLY_EARNINGS_KEY_SUFFIX,
    OECD_KEI_FLOW,
    OECD_KEI_MEASURE_OUT,
    OECD_KEI_QUARTER_END_CONCEPTS,
    OECD_KEI_SERIES,
    OECD_PDB_QUARTERLY_SERIES,
    OECD_QNA_FLOW,
    OECD_QNA_GDP_CONCEPT,
    OECD_QNA_GDP_KEY_SUFFIX,
    OECD_QSA_ENTRY_OUT,
    OECD_QSA_FLOW,
    OECD_QSA_KEY_SUFFIX,
    OECD_SHARE_PRICE_KEY_SUFFIX,
    OECD_SHARE_PRICE_MEASURE,
    OECD_ULC_FLOW,
)
from macropy.data.core.http import rate_limited_get
from macropy.data.core.periods import normalise_period, normalise_periods
from macropy.data.fetchers.oecd.fetcher_oecd_base import OecdFetcherBase

__all__ = ["OecdQuarterlyFetcher"]

logger = logging.getLogger(__name__)


class OecdQuarterlyFetcher(OecdFetcherBase):
    """Fetch quarterly OECD indicators from native and aggregated dataflows."""

    @property
    def source_config(self):
        return OECD_QUARTERLY_SOURCE_CONFIG

    def _fetch_with_progress(
        self, label: str, callback: Callable[[], pd.DataFrame]
    ) -> pd.DataFrame:
        self._report_progress(f"quarterly · {label}")
        return callback()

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
        """Fetch and merge the selected quarterly OECD dataflow series."""
        rate_concepts = {"GOV_BOND_YIELD_LT", "MONEY_MARKET_RATE"}
        result = (
            self._fetch_with_progress(
                "quarterly interest rates",
                lambda: self._fetch_oecd_rates(
                    oecd_areas, start_period, end_period, "Q"
                ),
            )
            if requested & rate_concepts
            else pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD"])
        )
        leading = {OECD_MEASURE_OUT[measure] for measure in OECD_CLI_MEASURES}
        if requested & leading:
            result = self._merge_frames(
                result,
                self._fetch_with_progress(
                    "CLI indicators",
                    lambda: self._fetch_oecd_monthly_indicators(
                        oecd_areas,
                        OECD_CLI_FLOW,
                        OECD_CLI_MEASURES,
                        OECD_CLI_KEY_SUFFIX,
                        start_period,
                        end_period,
                        "Q",
                    ),
                ),
            )
        if "SHARE_PRICE_INDEX" in requested:
            result = self._merge_frames(
                result,
                self._fetch_with_progress(
                    "share price index",
                    lambda: self._fetch_oecd_monthly_indicators(
                        oecd_areas,
                        OECD_FINMARK_FLOW,
                        [OECD_SHARE_PRICE_MEASURE],
                        OECD_SHARE_PRICE_KEY_SUFFIX,
                        start_period,
                        end_period,
                        "Q",
                    ),
                ),
            )

        for measure, concept in OECD_KEI_MEASURE_OUT.items():
            if concept not in requested:
                continue
            series = OECD_KEI_SERIES[measure]
            self._report_progress(f"quarterly · {concept}")
            suffix = (
                f".{series['unit']}.{series['activity']}."
                f"{series['adjustment']}.{series['transformation']}"
            )
            if series.get("frequency", "M") == "Q":
                kei_result = self._fetch_oecd_quarterly_kei_indicators(
                    areas, [measure], suffix, start_period, end_period
                )
            else:
                kei_result = self._fetch_oecd_monthly_indicators(
                    areas,
                    OECD_KEI_FLOW,
                    [measure],
                    suffix,
                    start_period,
                    end_period,
                    "Q",
                    measure_out=OECD_KEI_MEASURE_OUT,
                )
            result = self._merge_frames(result, kei_result)

        if "OECD_HOURLY_EARNINGS_MANUFACTURING" in requested:
            self._report_progress("quarterly · OECD_HOURLY_EARNINGS_MANUFACTURING")
            result = self._merge_frames(
                result,
                self._fetch_oecd_hourly_earnings(areas, start_period, end_period),
            )

        qsa_concepts = requested.intersection(OECD_QSA_ENTRY_OUT.values())
        if qsa_concepts:
            self._report_progress(
                "quarterly · QSA · " + ", ".join(sorted(qsa_concepts))
            )
            result = self._merge_frames(
                result,
                self._fetch_oecd_qsa(areas, start_period, end_period, qsa_concepts),
            )
        if OECD_QNA_GDP_CONCEPT in requested:
            self._report_progress(f"quarterly · {OECD_QNA_GDP_CONCEPT}")
            result = self._merge_frames(
                result, self._fetch_oecd_qna_gdp(areas, start_period, end_period)
            )

        for concept in sorted(requested.intersection(OECD_PDB_QUARTERLY_SERIES)):
            self._report_progress(f"quarterly · {concept}")
            result = self._merge_frames(
                result,
                self._fetch_oecd_pdb_quarterly_series(
                    areas,
                    concept,
                    OECD_PDB_QUARTERLY_SERIES[concept],
                    start_period,
                    end_period,
                ),
            )

        house_price_concepts = requested.intersection(OECD_AHPI_DEFAULT_CONCEPTS)
        if house_price_concepts:
            self._report_progress(
                "quarterly · AHPI · " + ", ".join(sorted(house_price_concepts))
            )
            result = self._merge_frames(
                result,
                self._fetch_oecd_ahpi(
                    areas, sorted(house_price_concepts), start_period, end_period
                ),
            )
        return result

    def _fetch_oecd_hourly_earnings(
        self,
        areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch seasonally adjusted quarterly manufacturing earnings index."""
        import requests as _requests

        concept = "OECD_HOURLY_EARNINGS_MANUFACTURING"
        iso3 = [ISO2_TO_ISO3[area] for area in areas if area in ISO2_TO_ISO3]
        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept])
        if not iso3:
            return empty
        key = f"{'+'.join(iso3)}{OECD_HOURLY_EARNINGS_KEY_SUFFIX}.Q"
        url = f"{OECD_SDMX_BASE}/data/{OECD_HOURLY_EARNINGS_FLOW}/{key}"
        params: Dict[str, str] = {}
        if start_period:
            start = normalise_period(start_period, "Q")
            params["startPeriod"] = f"{start.year}-Q{start.quarter}"
        if end_period:
            end = normalise_period(end_period, "Q")
            params["endPeriod"] = f"{end.year}-Q{end.quarter}"
        try:
            response = rate_limited_get(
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
            response.raise_for_status()
            payload = response.json()
            if "data" in payload and "dataSets" not in payload:
                payload = payload["data"]
            rows = self._parse_oecd_response(payload, measure_out={"EAR": concept})
            self._record_provenance(
                response,
                flow=OECD_HOURLY_EARNINGS_FLOW,
                key=key,
                concepts=[concept],
                areas=areas,
                frequency="Q",
                params=params,
            )
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_hourly_earnings, areas, start_period, end_period
            )
            if fallback is not None:
                return fallback
            self._record_query_error(
                flow=OECD_HOURLY_EARNINGS_FLOW,
                key=key,
                concepts=[concept],
                areas=areas,
                frequency="Q",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            logger.warning("OECD fetcher hourly earnings request/parse error: %s", exc)
            return empty
        if not rows:
            return empty
        result = pd.DataFrame(rows)
        result["TIME_PERIOD"] = normalise_periods(result["TIME_PERIOD"], "Q")
        result[concept] = pd.to_numeric(result[concept], errors="coerce")
        return result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)

    def _fetch_oecd_qsa(
        self,
        areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
        concepts: set[str],
    ) -> pd.DataFrame:
        """Fetch household and NPISH quarterly sector-account flows."""
        import requests as _requests

        columns = sorted(concepts)
        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", *columns])
        iso3 = [ISO2_TO_ISO3[area] for area in areas if area in ISO2_TO_ISO3]
        if not iso3:
            return empty
        key = f"Q.Y.{'+'.join(iso3)}{OECD_QSA_KEY_SUFFIX}"
        url = f"{OECD_SDMX_BASE}/data/{OECD_QSA_FLOW}/{key}"
        params: Dict[str, str] = {}
        start = normalise_period(start_period, "Q") if start_period else None
        end = normalise_period(end_period, "Q") if end_period else None
        if start is not None and end is None:
            params["lastNObservations"] = str(
                max(pd.Period.now("Q").ordinal - start.ordinal + 3, 1)
            )
        elif start is not None and end is not None:
            params["startPeriod"] = f"{start.year}-Q{start.quarter}"
            params["endPeriod"] = f"{end.year}-Q{end.quarter}"
        try:
            response = rate_limited_get(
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
            response.raise_for_status()
            payload = response.json()
            if "data" in payload and "dataSets" not in payload:
                payload = payload["data"]
            rows = self._parse_oecd_qsa_response(payload, OECD_QSA_ENTRY_OUT)
            self._record_provenance(
                response,
                flow=OECD_QSA_FLOW,
                key=key,
                concepts=columns,
                areas=areas,
                frequency="Q",
                params=params,
            )
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_qsa, areas, start_period, end_period, concepts
            )
            if fallback is not None:
                return fallback
            self._record_query_error(
                flow=OECD_QSA_FLOW,
                key=key,
                concepts=columns,
                areas=areas,
                frequency="Q",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            logger.warning("OECD fetcher QSA request/parse error: %s", exc)
            return empty
        if not rows:
            return empty
        result = pd.DataFrame(rows)
        result["TIME_PERIOD"] = normalise_periods(result["TIME_PERIOD"], "Q")
        for concept in columns:
            if concept in result:
                result[concept] = pd.to_numeric(result[concept], errors="coerce")
        if start is not None:
            result = result[result["TIME_PERIOD"] >= start]
        if end is not None:
            result = result[result["TIME_PERIOD"] <= end]
        return result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)

    def _fetch_oecd_pdb_quarterly_series(
        self,
        areas: List[str],
        concept: str,
        series_spec: Dict[str, str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch a native quarterly OECD Productivity Database index."""
        import requests as _requests

        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept])
        query_areas = [
            area for area in areas if area in OECD_AREAS and area in ISO2_TO_ISO3
        ]
        if len(query_areas) > 8:
            chunks = [
                query_areas[index : index + 8]
                for index in range(0, len(query_areas), 8)
            ]
            frames = [
                self._fetch_oecd_pdb_quarterly_series(
                    chunk, concept, series_spec, start_period, end_period
                )
                for chunk in chunks
            ]
            populated = [frame for frame in frames if not frame.empty]
            if not populated:
                return empty
            result = pd.concat(populated, ignore_index=True, sort=False)
            return (
                result.drop_duplicates(["REF_AREA", "TIME_PERIOD"], keep="last")
                .sort_values(["REF_AREA", "TIME_PERIOD"])
                .reset_index(drop=True)
            )
        iso3 = [ISO2_TO_ISO3[area] for area in query_areas]
        if not iso3:
            return empty
        measure = series_spec["measure"]
        key = f"{'+'.join(iso3)}{series_spec['key_suffix']}"
        url = f"{OECD_SDMX_BASE}/data/{OECD_ULC_FLOW}/{key}"
        params: Dict[str, str] = {}
        start = normalise_period(start_period, "Q") if start_period else None
        end = normalise_period(end_period, "Q") if end_period else None
        if start is not None and end is None:
            params["lastNObservations"] = str(
                max(pd.Period.now("Q").ordinal - start.ordinal + 5, 1)
            )
        elif start is not None:
            params["startPeriod"] = f"{start.year}-Q{start.quarter}"
        if end is not None:
            params["endPeriod"] = f"{end.year}-Q{end.quarter}"
        request_client = _requests.Session()
        # This workspace's configured proxy is unavailable; direct OECD HTTPS
        # connections are used by the live mapping checker as well.
        request_client.trust_env = False
        try:
            response = rate_limited_get(
                request_client,
                "oecd",
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
                min_interval=OECD_REQUEST_DELAY,
                retries=self._retry,
                logger_override=logger,
            )
            response.raise_for_status()
            payload = response.json()
            rows = self._parse_oecd_response(payload, measure_out={measure: concept})
            self._record_provenance(
                response,
                flow=OECD_ULC_FLOW,
                key=key,
                concepts=[concept],
                areas=areas,
                frequency="Q",
                params=params,
            )
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_pdb_quarterly_series,
                areas,
                concept,
                series_spec,
                start_period,
                end_period,
            )
            if fallback is not None:
                return fallback
            self._record_query_error(
                flow=OECD_ULC_FLOW,
                key=key,
                concepts=[concept],
                areas=areas,
                frequency="Q",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            logger.warning("OECD fetcher PDB quarterly request/parse error: %s", exc)
            return empty
        request_client.close()
        if not rows:
            return empty
        result = pd.DataFrame(rows)
        result["TIME_PERIOD"] = normalise_periods(result["TIME_PERIOD"], "Q")
        result[concept] = pd.to_numeric(result[concept], errors="coerce")
        if start is not None:
            result = result[result["TIME_PERIOD"] >= start]
        if end is not None:
            result = result[result["TIME_PERIOD"] <= end]
        return result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)

    def _fetch_oecd_qna_gdp(
        self,
        areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch OECD QNA real GDP as a separate quarterly validation series."""
        import requests as _requests

        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", OECD_QNA_GDP_CONCEPT])
        iso3 = [ISO2_TO_ISO3[area] for area in areas if area in ISO2_TO_ISO3]
        if not iso3:
            return empty
        key = f"Q.Y.{'+'.join(iso3)}{OECD_QNA_GDP_KEY_SUFFIX}"
        url = f"{OECD_SDMX_BASE}/data/{OECD_QNA_FLOW}/{key}"
        start = normalise_period(start_period, "Q") if start_period else None
        end = normalise_period(end_period, "Q") if end_period else None
        params: Dict[str, str] = {}
        if start is not None and end is None:
            params["lastNObservations"] = str(
                max(pd.Period.now("Q").ordinal - start.ordinal + 3, 1)
            )
        elif start is not None and end is not None:
            params["startPeriod"] = f"{start.year}-Q{start.quarter}"
            params["endPeriod"] = f"{end.year}-Q{end.quarter}"
        try:
            response = rate_limited_get(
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
            response.raise_for_status()
            payload = response.json()
            if "data" in payload and "dataSets" not in payload:
                payload = payload["data"]
            rows = self._parse_oecd_qna_gdp_response(payload)
            self._record_provenance(
                response,
                flow=OECD_QNA_FLOW,
                key=key,
                concepts=[OECD_QNA_GDP_CONCEPT],
                areas=areas,
                frequency="Q",
                params=params,
                aggregation="native quarterly provider observation",
                output_frequency="Q",
            )
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_qna_gdp, areas, start_period, end_period
            )
            if fallback is not None:
                return fallback
            self._record_query_error(
                flow=OECD_QNA_FLOW,
                key=key,
                concepts=[OECD_QNA_GDP_CONCEPT],
                areas=areas,
                frequency="Q",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            logger.warning("OECD fetcher QNA GDP request/parse error: %s", exc)
            return empty
        if not rows:
            return empty
        result = pd.DataFrame(rows)
        result["TIME_PERIOD"] = normalise_periods(result["TIME_PERIOD"], "Q")
        result[OECD_QNA_GDP_CONCEPT] = pd.to_numeric(
            result[OECD_QNA_GDP_CONCEPT], errors="coerce"
        )
        if start is not None:
            result = result[result["TIME_PERIOD"] >= start]
        if end is not None:
            result = result[result["TIME_PERIOD"] <= end]
        return (
            result.reindex(columns=["REF_AREA", "TIME_PERIOD", OECD_QNA_GDP_CONCEPT])
            .sort_values(["REF_AREA", "TIME_PERIOD"])
            .reset_index(drop=True)
        )

    @staticmethod
    def _parse_oecd_qna_gdp_response(payload: dict) -> List[Dict]:
        """Parse selected GDP transaction observations from OECD QNA SDMX JSON."""
        if "data" in payload and "dataSets" not in payload:
            payload = payload["data"]
        structures = payload.get("structures") or [payload.get("structure", {})]
        if not structures or not structures[0]:
            return []
        dimensions = structures[0].get("dimensions", {})
        series_dims = dimensions.get("series", [])
        obs_dims = dimensions.get("observation", [])
        if not series_dims or not obs_dims:
            return []

        def dim_index(name: str) -> int:
            return next(
                (idx for idx, dim in enumerate(series_dims) if dim.get("id") == name),
                -1,
            )

        area_pos = dim_index("REF_AREA")
        transaction_pos = dim_index("TRANSACTION")
        if area_pos < 0 or transaction_pos < 0:
            return []
        area_values = [
            value.get("id") for value in series_dims[area_pos].get("values", [])
        ]
        transaction_values = [
            value.get("id") for value in series_dims[transaction_pos].get("values", [])
        ]
        time_values = [value.get("id") for value in obs_dims[0].get("values", [])]
        datasets = payload.get("dataSets", [])
        series = datasets[0].get("series", {}) if datasets else {}
        rows: list[Dict] = []
        for key, series_data in series.items():
            parts = key.split(":")
            try:
                area3 = area_values[int(parts[area_pos])]
                transaction = transaction_values[int(parts[transaction_pos])]
            except (IndexError, ValueError):
                continue
            if transaction != "B1GQ":
                continue
            area2 = ISO3_TO_ISO2.get(area3, area3)
            for time_index, observation in series_data.get("observations", {}).items():
                try:
                    period = time_values[int(time_index)]
                    value = observation[0] if observation else None
                except (IndexError, ValueError):
                    continue
                rows.append(
                    {
                        "REF_AREA": area2,
                        "TIME_PERIOD": period,
                        OECD_QNA_GDP_CONCEPT: value,
                    }
                )
        return rows

    def _fetch_oecd_monthly_indicators(
        self,
        areas: List[str],
        flow: str,
        measures: List[str],
        suffix: str,
        start_period: Optional[str],
        end_period: Optional[str],
        output_frequency: str,
        *,
        measure_out: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """Fetch OECD monthly indicators and aggregate them to the panel frequency."""
        import requests as _requests

        measure_out = measure_out or OECD_MEASURE_OUT
        concepts = [measure_out[measure] for measure in measures]
        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", *concepts])
        iso3 = [ISO2_TO_ISO3[area] for area in areas if area in ISO2_TO_ISO3]
        if not iso3:
            return empty
        key = f"{'+'.join(iso3)}.M.{'+'.join(measures)}{suffix}"
        url = f"{OECD_SDMX_BASE}/data/{flow}/{key}"
        params: Dict[str, str] = {}
        if start_period:
            start = normalise_period(start_period, output_frequency)
            start_month = (
                pd.Period(str(start), freq="Q").asfreq("M", how="start")
                if output_frequency == "Q"
                else pd.Period(f"{start}-01", freq="M")
            )
            # DF_CLI can truncate a multi-measure startPeriod request to one
            # observation. The documented last-N path is stable; filter the
            # returned monthly observations locally below.
            params["lastNObservations"] = str(
                pd.Period.now("M").ordinal - start_month.ordinal + 3
            )
        request_client = _requests.Session()
        request_client.trust_env = False
        try:
            response = rate_limited_get(
                request_client,
                "oecd",
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
                min_interval=OECD_REQUEST_DELAY,
                retries=self._retry,
                logger_override=logger,
            )
            if response.status_code != 200:
                request_client.close()
                fallback = self._retry_each_area(
                    self._fetch_oecd_monthly_indicators,
                    areas,
                    flow,
                    measures,
                    suffix,
                    start_period,
                    end_period,
                    output_frequency,
                    measure_out=measure_out,
                )
                if fallback is not None:
                    return fallback
                logger.warning(
                    "OECD fetcher monthly indicators: HTTP %d.", response.status_code
                )
                self._record_query_error(
                    flow=flow,
                    key=key,
                    concepts=concepts,
                    areas=areas,
                    frequency="M",
                    params=params,
                    error=f"HTTP {response.status_code}",
                    request_url=response.url,
                )
                return empty
            payload = response.json()
            if "data" in payload and "dataSets" not in payload:
                payload = payload["data"]
            rows = self._parse_oecd_response(payload, measure_out=measure_out)
            self._record_provenance(
                response,
                flow=flow,
                key=key,
                concepts=concepts,
                areas=areas,
                frequency="M",
                params=params,
                aggregation=(
                    "last"
                    if output_frequency == "Q" and concepts == ["SHARE_PRICE_INDEX"]
                    else "mean"
                    if output_frequency == "Q"
                    else "native"
                ),
                output_frequency=output_frequency,
            )
        except Exception as exc:
            request_client.close()
            fallback = self._retry_each_area(
                self._fetch_oecd_monthly_indicators,
                areas,
                flow,
                measures,
                suffix,
                start_period,
                end_period,
                output_frequency,
                measure_out=measure_out,
            )
            if fallback is not None:
                return fallback
            logger.warning(
                "OECD fetcher monthly indicators: request/parse error â€” %s", exc
            )
            self._record_query_error(
                flow=flow,
                key=key,
                concepts=concepts,
                areas=areas,
                frequency="M",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            return empty
        request_client.close()
        if not rows:
            return empty
        monthly = pd.DataFrame(rows)
        monthly["TIME_PERIOD"] = pd.PeriodIndex(monthly["TIME_PERIOD"], freq="M")
        for concept in concepts:
            if concept in monthly:
                monthly[concept] = pd.to_numeric(monthly[concept], errors="coerce")
        monthly = monthly.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(
            drop=True
        )
        monthly["TIME_PERIOD"] = monthly["TIME_PERIOD"].dt.asfreq("Q")
        # Confidence and CLI are monthly state indicators: quarterly means
        # reduce month-end noise. Share prices and monetary stock indexes use
        # the quarter-end observation.
        aggregations = {
            concept: (
                "last"
                if concept == "SHARE_PRICE_INDEX"
                or concept in OECD_KEI_QUARTER_END_CONCEPTS
                else "mean"
            )
            for concept in concepts
        }
        result = (
            monthly.groupby(["REF_AREA", "TIME_PERIOD"], as_index=False)[concepts]
            .agg(aggregations)
            .sort_values(["REF_AREA", "TIME_PERIOD"])
            .reset_index(drop=True)
        )
        if start_period:
            result = result[
                result["TIME_PERIOD"]
                >= normalise_period(start_period, output_frequency)
            ]
        if end_period:
            result = result[
                result["TIME_PERIOD"] <= normalise_period(end_period, output_frequency)
            ]
        return result.reset_index(drop=True)

    def _fetch_oecd_quarterly_kei_indicators(
        self,
        areas: List[str],
        measures: List[str],
        suffix: str,
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch native quarterly KEI index levels without provider growth rates."""
        import requests as _requests

        concepts = [OECD_KEI_MEASURE_OUT[measure] for measure in measures]
        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", *concepts])
        iso3 = [ISO2_TO_ISO3[area] for area in areas if area in ISO2_TO_ISO3]
        if not iso3:
            return empty
        key = f"{'+'.join(iso3)}.Q.{'+'.join(measures)}{suffix}"
        url = f"{OECD_SDMX_BASE}/data/{OECD_KEI_FLOW}/{key}"
        params: Dict[str, str] = {}
        if start_period and not end_period:
            start = normalise_period(start_period, "Q")
            params["lastNObservations"] = str(
                pd.Period.now("Q").ordinal - start.ordinal + 5
            )
        else:
            if start_period:
                start = normalise_period(start_period, "Q")
                params["startPeriod"] = f"{start.year}-Q{start.quarter}"
            if end_period:
                end = normalise_period(end_period, "Q")
                params["endPeriod"] = f"{end.year}-Q{end.quarter}"
        request_client = _requests.Session()
        request_client.trust_env = False
        try:
            response = rate_limited_get(
                request_client,
                "oecd",
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
                min_interval=OECD_REQUEST_DELAY,
                retries=self._retry,
                logger_override=logger,
            )
            if response.status_code != 200:
                request_client.close()
                fallback = self._retry_each_area(
                    self._fetch_oecd_quarterly_kei_indicators,
                    areas,
                    measures,
                    suffix,
                    start_period,
                    end_period,
                )
                if fallback is not None:
                    return fallback
                logger.warning(
                    "OECD fetcher quarterly KEI indicators: HTTP %d.",
                    response.status_code,
                )
                self._record_query_error(
                    flow=OECD_KEI_FLOW,
                    key=key,
                    concepts=concepts,
                    areas=areas,
                    frequency="Q",
                    params=params,
                    error=f"HTTP {response.status_code}",
                    request_url=response.url,
                )
                return empty
            payload = response.json()
            if "data" in payload and "dataSets" not in payload:
                payload = payload["data"]
            rows = self._parse_oecd_response(payload, measure_out=OECD_KEI_MEASURE_OUT)
            self._record_provenance(
                response,
                flow=OECD_KEI_FLOW,
                key=key,
                concepts=concepts,
                areas=areas,
                frequency="Q",
                params=params,
                aggregation="native quarterly provider observation",
                output_frequency="Q",
            )
        except Exception as exc:
            request_client.close()
            fallback = self._retry_each_area(
                self._fetch_oecd_quarterly_kei_indicators,
                areas,
                measures,
                suffix,
                start_period,
                end_period,
            )
            if fallback is not None:
                return fallback
            self._record_query_error(
                flow=OECD_KEI_FLOW,
                key=key,
                concepts=concepts,
                areas=areas,
                frequency="Q",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            logger.warning("OECD fetcher quarterly KEI request/parse error: %s", exc)
            return empty
        request_client.close()
        if not rows:
            return empty
        result = pd.DataFrame(rows)
        result["TIME_PERIOD"] = normalise_periods(result["TIME_PERIOD"], "Q")
        for concept in concepts:
            if concept in result:
                result[concept] = pd.to_numeric(result[concept], errors="coerce")
        if start_period:
            result = result[
                result["TIME_PERIOD"] >= normalise_period(start_period, "Q")
            ]
        if end_period:
            result = result[result["TIME_PERIOD"] <= normalise_period(end_period, "Q")]
        return (
            result.reindex(columns=["REF_AREA", "TIME_PERIOD", *concepts])
            .sort_values(["REF_AREA", "TIME_PERIOD"])
            .reset_index(drop=True)
        )

    def _fetch_oecd_ahpi(
        self,
        areas: List[str],
        concepts: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch quarterly OECD house-price and valuation series as indexes."""
        import requests as _requests

        empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", *concepts])
        iso3 = [ISO2_TO_ISO3[area] for area in areas if area in ISO2_TO_ISO3]
        if not iso3:
            return empty
        measures = [
            measure
            for measure, concept in OECD_AHPI_MEASURE_OUT.items()
            if concept in concepts
        ]
        key = f"{'+'.join(iso3)}.Q.{'+'.join(measures)}.IX"
        url = f"{OECD_SDMX_BASE}/data/{OECD_AHPI_FLOW}/{key}"
        params: Dict[str, str] = {}
        if start_period:
            start = normalise_period(start_period, "Q")
            params["startPeriod"] = f"{start.year}-Q{start.quarter}"
        if end_period:
            end = normalise_period(end_period, "Q")
            params["endPeriod"] = f"{end.year}-Q{end.quarter}"
        try:
            response = rate_limited_get(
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
            response.raise_for_status()
            rows = self._parse_oecd_response(
                response.json(), measure_out=OECD_AHPI_MEASURE_OUT
            )
            self._record_provenance(
                response,
                flow=OECD_AHPI_FLOW,
                key=key,
                concepts=concepts,
                areas=areas,
                frequency="Q",
                params=params,
            )
        except Exception as exc:
            fallback = self._retry_each_area(
                self._fetch_oecd_ahpi, areas, concepts, start_period, end_period
            )
            if fallback is not None:
                return fallback
            self._record_query_error(
                flow=OECD_AHPI_FLOW,
                key=key,
                concepts=concepts,
                areas=areas,
                frequency="Q",
                params=params,
                error=exc,
                request_url=getattr(locals().get("response"), "url", ""),
            )
            logger.warning("OECD fetcher AHPI request/parse error: %s", exc)
            return empty
        if not rows:
            return empty
        frame = pd.DataFrame(rows)
        frame["TIME_PERIOD"] = normalise_periods(frame["TIME_PERIOD"], "Q")
        frame = frame.reindex(columns=["REF_AREA", "TIME_PERIOD", *concepts])
        return frame.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)

    @staticmethod
    def _parse_oecd_qsa_response(
        payload: dict, entry_measure_out: Dict[str, str]
    ) -> List[Dict]:
        """Parse QSA series by area, transaction, and accounting entry."""
        if "data" in payload and "dataSets" not in payload:
            payload = payload["data"]
        structures = payload.get("structures")
        if structures:
            structure = structures[0]
            datasets = payload.get("dataSets", [])
            series_dims = structure.get("dimensions", {}).get("series", [])
            obs_dims = structure.get("dimensions", {}).get("observation", [])
        else:
            structure = payload.get("structure", {})
            datasets = payload.get("dataSets", [])
            series_dims = structure.get("dimensions", {}).get("series", [])
            obs_dims = structure.get("dimensions", {}).get("observation", [])
        if not datasets or not series_dims or not obs_dims:
            return []
        positions = {dim.get("id"): i for i, dim in enumerate(series_dims)}
        required = {"REF_AREA", "TRANSACTION", "ACCOUNTING_ENTRY"}
        if not required.issubset(positions):
            return []
        area_values = {
            pos: dim.get("values", []) for pos, dim in enumerate(series_dims)
        }
        time_values = obs_dims[0].get("values", [])
        result: Dict[tuple[str, str], Dict] = {}
        for key, series in datasets[0].get("series", {}).items():
            try:
                indexes = [int(part) for part in key.split(":")]
                values = {
                    dim["id"]: area_values[pos][indexes[pos]]["id"]
                    for pos, dim in enumerate(series_dims)
                }
                concept = entry_measure_out.get(
                    f"{values['TRANSACTION']}:{values['ACCOUNTING_ENTRY']}"
                )
                area = ISO3_TO_ISO2.get(values["REF_AREA"], values["REF_AREA"])
            except (IndexError, KeyError, ValueError):
                continue
            if concept is None:
                continue
            for obs_key, observation in series.get("observations", {}).items():
                try:
                    period = time_values[int(obs_key)]["id"]
                    value = observation[0]
                except (IndexError, KeyError, TypeError, ValueError):
                    continue
                row = result.setdefault(
                    (area, period), {"REF_AREA": area, "TIME_PERIOD": period}
                )
                row[concept] = value
        return list(result.values())

    def fetch(
        self,
        concepts: Optional[List[str]] = None,
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        if frequency is not None and frequency.upper() != "Q":
            raise ValueError("OecdQuarterlyFetcher supports quarterly ('Q') data only.")
        return super().fetch(
            concepts=concepts,
            ref_areas=ref_areas,
            start_period=start_period,
            end_period=end_period,
            frequency="Q",
        )
