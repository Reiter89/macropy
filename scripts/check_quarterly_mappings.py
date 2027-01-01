"""Live-check configured IMF and OECD quarterly provider mappings.

This is an opt-in diagnostic, not a unit test. It requests a recent window for
each configured concept and area, then writes one row per mapping attempt. A
successful HTTP response with no observations is reported separately from an
HTTP, transport, or parse failure.

Examples
--------
python scripts/check_quarterly_mappings.py
python scripts/check_quarterly_mappings.py --areas US,DE,GB,CH,JP,CN,AU,IN
python scripts/check_quarterly_mappings.py --all-areas --start-period 1990-Q1
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from macropy.config.data.fetchers.imf.config_imf_areas import (  # noqa: E402
    IMF_ISO2_TO_ISO3,
)
from macropy.config.data.fetchers.imf.config_imf_quarterly import (  # noqa: E402
    IMF_QUARTERLY_BASE_URL,
    IMF_QUARTERLY_SDMX21_BASE_URL,
    IMF_QUARTERLY_SERIES,
)
from macropy.config.data.fetchers.oecd.config_oecd_areas import (  # noqa: E402
    ISO2_TO_ISO3,
    OECD_AREAS,
)
from macropy.config.data.fetchers.oecd.config_oecd_common import (  # noqa: E402
    OECD_FINMARK_FLOW,
    OECD_MEASURE_OUT,
    OECD_RATE_KEY_SUFFIX,
    OECD_SDMX_BASE,
    OECD_SERIES_METADATA,
)
from macropy.config.data.fetchers.oecd.config_oecd_quarterly import (  # noqa: E402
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
from macropy.data.core.http import rate_limited_get  # noqa: E402
from macropy.data.core.periods import normalise_period  # noqa: E402
from macropy.data.fetchers.imf.fetcher_imf_quarterly import (  # noqa: E402
    ImfQuarterlyFetcher,
)
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import (  # noqa: E402
    OecdQuarterlyFetcher,
)

DEFAULT_AREAS = ("US", "DE", "GB", "CH", "JP", "CN", "AU", "IN")
DEFAULT_START_PERIOD = "2015-Q1"
DEFAULT_OUTPUT = ROOT / "docs/development/data/quarterly-mapping-report.csv"
TIMEOUT_SECONDS = 15
RETRIES = 1
REQUEST_DELAY_SECONDS = 5.0


@dataclass
class CheckRow:
    provider: str
    dataset: str
    concept: str
    area: str
    native_frequency: str
    request_frequency: str
    unit: str
    price_basis: str
    seasonal_adjustment: str
    provider_transformation: str
    quarterly_aggregation: str
    request_key: str
    status: str
    observations: int = 0
    first_period: str = ""
    last_period: str = ""
    http_status: int | str = ""
    request_url: str = ""
    detail: str = ""


class MappingChecker:
    """Small rate-limited wrapper around the provider data endpoints."""

    def __init__(
        self,
        start_period: str,
        end_period: str | None,
        *,
        timeout: float = TIMEOUT_SECONDS,
        retries: int = RETRIES,
        ignore_proxy: bool = False,
        delay: float = REQUEST_DELAY_SECONDS,
    ) -> None:
        self.start_period = start_period
        self.end_period = end_period
        self.timeout = timeout
        self.retries = retries
        self.delay = delay
        self.session = requests.Session()
        self.session.trust_env = not ignore_proxy
        self.session.headers.update({"Accept": "application/json"})

    def request(
        self,
        url: str,
        params: dict[str, str],
        *,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any | None, int | str, str, str]:
        provider = "oecd" if "oecd.org" in url else "imf"
        try:
            response = rate_limited_get(
                self.session,
                provider,
                url,
                params=params,
                headers=headers,
                timeout=self.timeout,
                min_interval=self.delay,
                retries=self.retries,
                logger_override=logging.getLogger(__name__),
            )
        except requests.RequestException as exc:
            return None, "", url, f"{type(exc).__name__}: {exc}"
        if response.status_code != 200:
            detail = f"HTTP {response.status_code}: {response.text[:240]}"
            return None, response.status_code, response.url, detail
        try:
            if "xml" in response.headers.get("Content-Type", "").lower():
                return response.content, response.status_code, response.url, ""
            return response.json(), response.status_code, response.url, ""
        except ValueError as exc:
            return None, response.status_code, response.url, f"invalid JSON: {exc}"

    @staticmethod
    def observation_count(payload: Any) -> int:
        """Count SDMX 2.1/3.0 observations without interpreting dimensions."""
        data = payload.get("data", payload) if isinstance(payload, dict) else {}
        datasets = data.get("dataSets", []) if isinstance(data, dict) else []
        count = 0
        for dataset in datasets:
            for series in dataset.get("series", {}).values():
                count += len(series.get("observations", {}))
            # SDMX can place observations directly at the data-set level.
            count += len(dataset.get("observations", {}))
        return count

    @staticmethod
    def time_values(payload: Any) -> list[str]:
        data = payload.get("data", payload) if isinstance(payload, dict) else {}
        structures = data.get("structures") or (
            [payload["structure"]]
            if isinstance(payload, dict) and payload.get("structure")
            else []
        )
        if not structures:
            return []
        dims = structures[0].get("dimensions", {})
        for dimension_group in ("observation", "series"):
            for dimension in dims.get(dimension_group, []):
                if dimension.get("id") in {"TIME_PERIOD", "TIME"}:
                    return [
                        str(item.get("value", item.get("id", "")))
                        for item in dimension.get("values", [])
                    ]
        return []

    def check_imf(self, concept: str, area: str) -> CheckRow:
        spec = IMF_QUARTERLY_SERIES[concept]
        area3 = IMF_ISO2_TO_ISO3.get(area)
        row = base_row("IMF", spec.get("flow", ""), concept, area, spec)
        if spec.get("global"):
            area3 = "G001"
            row.area = "G001"
        if area3 is None:
            row.status = "unmapped_area"
            row.detail = "No IMF ISO-3 mapping for requested area."
            return row
        unit_by_area = spec.get("unit_by_area", {})
        if unit_by_area and area3 not in unit_by_area:
            row.status = "no_unit_mapping"
            row.detail = "No provider unit/key variant is configured for this area."
            return row
        unit = unit_by_area.get(area3, "")
        if unit:
            row.unit = unit
        key = str(spec["key"]).format(area=area3, unit=unit)
        if spec.get("api_version") == "2.1":
            flow_ref = (
                f"{spec.get('agency', 'IMF.STA')},{spec['flow']},"
                f"{spec.get('flow_version', 'latest')}"
            )
            url = f"{IMF_QUARTERLY_SDMX21_BASE_URL}/data/{flow_ref}/{key}"
            request_headers = {"Accept": "*/*"}
        else:
            url = (
                f"{IMF_QUARTERLY_BASE_URL}/data/dataflow/"
                f"{spec.get('agency', 'IMF.STA')}/{spec['flow']}/+/{key}"
            )
            request_headers = None
        row.request_key = key
        params = {"startPeriod": self.start_period}
        if self.end_period:
            params["endPeriod"] = self.end_period
        payload, status, request_url, detail = self.request(
            url, params, headers=request_headers
        )
        row.http_status = status
        row.request_url = request_url
        if payload is None:
            row.status = "http_error" if status else "request_error"
            row.detail = detail
            return row
        if spec.get("api_version") == "2.1":
            observations, _series_metadata = ImfQuarterlyFetcher._parse_sdmx21_xml(
                payload
            )
        else:
            observations = ImfQuarterlyFetcher._parse_observations(payload)
        start = normalise_period(self.start_period, "Q")
        end = normalise_period(self.end_period, "Q") if self.end_period else None
        periods = sorted(
            period
            for period, _ in observations
            if period >= start and (end is None or period <= end)
        )
        row.observations = len(periods)
        row.first_period = str(periods[0]) if periods else ""
        row.last_period = str(periods[-1]) if periods else ""
        row.status = "ok" if row.observations else "no_data"
        if not periods and row.observations:
            row.detail = "Observations returned; TIME_PERIOD dimension not found."
        return row

    def check_oecd(self, concept: str, area: str) -> CheckRow:
        area3 = ISO2_TO_ISO3.get(area)
        metadata = OECD_SERIES_METADATA.get(concept, {})
        row = base_row("OECD", "", concept, area, metadata)
        row.native_frequency = (
            "Q"
            if concept
            in {
                "OECD_HOUSE_PRICE_NOMINAL",
                "OECD_HOUSE_PRICE_REAL",
                "OECD_RENT_PRICE_INDEX",
                "OECD_HOUSE_PRICE_TO_RENT",
                "OECD_HOUSE_PRICE_TO_INCOME",
            }
            else (
                "M"
                if concept
                in {
                    "OECD_CLI",
                    "BUSINESS_CONFIDENCE",
                    "CONSUMER_CONFIDENCE",
                    "SHARE_PRICE_INDEX",
                }
                else "Q"
            )
        )
        row.request_frequency = row.native_frequency
        if area3 is None:
            row.status = "unmapped_area"
            row.detail = "No OECD ISO-3 mapping for requested area."
            return row

        measure = ""
        if concept in {"GOV_BOND_YIELD_LT", "MONEY_MARKET_RATE"}:
            row.dataset = OECD_FINMARK_FLOW
            measure = next(
                code for code, out in OECD_MEASURE_OUT.items() if out == concept
            )
            if area not in OECD_AREAS:
                row.status = "not_in_fetcher_area_set"
                row.detail = "Current OECD rate fetcher requests member areas only."
                return row
            key = f"{area3}.Q.{measure}{OECD_RATE_KEY_SUFFIX}"
            row.unit = "% per annum; see provider metadata"
        elif concept in {"OECD_CLI", "BUSINESS_CONFIDENCE", "CONSUMER_CONFIDENCE"}:
            row.dataset = OECD_CLI_FLOW
            measure = next(
                code for code, out in OECD_MEASURE_OUT.items() if out == concept
            )
            if area not in OECD_AREAS:
                row.status = "not_in_fetcher_area_set"
                row.detail = "Current OECD CLI fetcher requests member areas only."
                return row
            row.request_frequency = "M"
            key = f"{area3}.M.{measure}{OECD_CLI_KEY_SUFFIX}"
            row.quarterly_aggregation = "mean of monthly observations"
        elif concept == "SHARE_PRICE_INDEX":
            row.dataset = OECD_FINMARK_FLOW
            if area not in OECD_AREAS:
                row.status = "not_in_fetcher_area_set"
                row.detail = (
                    "Current OECD share-price fetcher requests member areas only."
                )
                return row
            row.request_frequency = "M"
            key = f"{area3}.M.{OECD_SHARE_PRICE_MEASURE}{OECD_SHARE_PRICE_KEY_SUFFIX}"
            row.quarterly_aggregation = "last monthly observation in quarter"
        elif concept == "OECD_HOURLY_EARNINGS_MANUFACTURING":
            row.dataset = OECD_HOURLY_EARNINGS_FLOW
            measure = "EAR"
            key = f"{area3}{OECD_HOURLY_EARNINGS_KEY_SUFFIX}.Q"
        elif concept in OECD_KEI_MEASURE_OUT.values():
            row.dataset = OECD_KEI_FLOW
            measure = next(
                code
                for code, output in OECD_KEI_MEASURE_OUT.items()
                if output == concept
            )
            spec = OECD_KEI_SERIES[measure]
            row.native_frequency = spec.get("frequency", "M")
            row.request_frequency = row.native_frequency
            if row.request_frequency == "M":
                row.quarterly_aggregation = (
                    "last monthly observation in quarter"
                    if concept in OECD_KEI_QUARTER_END_CONCEPTS
                    else "mean of monthly index levels"
                )
            key = (
                f"{area3}.{row.request_frequency}.{measure}.{spec['unit']}."
                f"{spec['activity']}.{spec['adjustment']}.{spec['transformation']}"
            )
        elif concept in OECD_QSA_ENTRY_OUT.values():
            row.dataset = OECD_QSA_FLOW
            row.request_frequency = "Q"
            mapping = {
                "OECD_QSA_HH_NPISH_DISPOSABLE_INCOME_GROSS_XDC": "B6G",
                "OECD_QSA_HH_NPISH_GROSS_SAVING_XDC": "B8G",
                "OECD_QSA_HH_NPISH_NET_LENDING_XDC": "B9",
            }
            measure = mapping[concept]
            key = f"Q.Y.{area3}{OECD_QSA_KEY_SUFFIX}"
        elif concept == OECD_QNA_GDP_CONCEPT:
            row.dataset = OECD_QNA_FLOW
            row.request_frequency = "Q"
            measure = "B1GQ"
            key = f"Q.Y.{area3}{OECD_QNA_GDP_KEY_SUFFIX}"
        elif concept in OECD_PDB_QUARTERLY_SERIES:
            row.dataset = OECD_ULC_FLOW
            row.request_frequency = "Q"
            series_spec = OECD_PDB_QUARTERLY_SERIES[concept]
            measure = series_spec["measure"]
            key = f"{area3}{series_spec['key_suffix']}"
        else:
            row.dataset = OECD_AHPI_FLOW
            measure = next(
                code for code, out in OECD_AHPI_MEASURE_OUT.items() if out == concept
            )
            key = f"{area3}.Q.{measure}.IX"
            row.unit = metadata.get("unit", "index")
            row.price_basis = metadata.get("price_basis", "")
            row.seasonal_adjustment = metadata.get("seasonal_adjustment", "")
            row.provider_transformation = metadata.get("provider_transformation", "")

        url = f"{OECD_SDMX_BASE}/data/{row.dataset}/{key}"
        row.request_key = key
        start = self.start_period
        end = self.end_period
        if row.request_frequency == "M":
            start = quarter_to_month(self.start_period, last_month=False)
            end = quarter_to_month(self.end_period, last_month=True) if end else None
        params = {"startPeriod": start}
        if end:
            params["endPeriod"] = end
        payload, status, request_url, detail = self.request(url, params)
        row.http_status = status
        row.request_url = request_url
        if payload is None:
            row.status = "http_error" if status else "request_error"
            row.detail = detail
            return row
        if row.dataset == OECD_QSA_FLOW:
            parsed = OecdQuarterlyFetcher()._parse_oecd_qsa_response(
                payload, OECD_QSA_ENTRY_OUT
            )
        elif row.dataset == OECD_QNA_FLOW:
            parsed = OecdQuarterlyFetcher()._parse_oecd_qna_gdp_response(payload)
        else:
            parsed = OecdQuarterlyFetcher()._parse_oecd_response(
                payload, measure_out={measure: concept}
            )
        values = [item for item in parsed if item.get(concept) is not None]
        periods = sorted(str(item["TIME_PERIOD"]) for item in values)
        row.observations = len(values)
        row.first_period = periods[0] if periods else ""
        row.last_period = periods[-1] if periods else ""
        row.status = "ok" if row.observations else "no_data"
        if not values and self.observation_count(payload):
            row.detail = (
                "Response had observations but not for the requested area/measure key."
            )
        return row

    def check_oecd_batched(
        self, concepts: list[str], areas: list[str]
    ) -> list[CheckRow]:
        """Check OECD mappings in four grouped requests to respect API limits."""
        member_areas = [
            area for area in areas if area in OECD_AREAS and area in ISO2_TO_ISO3
        ]
        all_areas = [area for area in areas if area in ISO2_TO_ISO3]
        groups = [
            {
                "concepts": ["GOV_BOND_YIELD_LT", "MONEY_MARKET_RATE"],
                "flow": OECD_FINMARK_FLOW,
                "frequency": "Q",
                "areas": member_areas,
                "measures": ["IRLT", "IR3TIB"],
                "suffix": OECD_RATE_KEY_SUFFIX,
                "aggregation": "none; quarterly provider observation",
            },
            {
                "concepts": ["OECD_CLI", "BUSINESS_CONFIDENCE", "CONSUMER_CONFIDENCE"],
                "flow": OECD_CLI_FLOW,
                "frequency": "M",
                "areas": member_areas,
                "measures": OECD_CLI_MEASURES,
                "suffix": OECD_CLI_KEY_SUFFIX,
                "aggregation": "mean of monthly observations",
            },
            {
                "concepts": ["SHARE_PRICE_INDEX"],
                "flow": OECD_FINMARK_FLOW,
                "frequency": "M",
                "areas": member_areas,
                "measures": [OECD_SHARE_PRICE_MEASURE],
                "suffix": OECD_SHARE_PRICE_KEY_SUFFIX,
                "aggregation": "last monthly observation in quarter",
            },
            {
                "concepts": ["OECD_RETAIL_TRADE_VOLUME"],
                "flow": OECD_KEI_FLOW,
                "frequency": "M",
                "areas": all_areas,
                "measures": ["TOVM"],
                "suffix": ".IX.G47.Y._Z",
                "aggregation": "mean of monthly index levels",
            },
            {
                "concepts": ["OECD_PASSENGER_CAR_REGISTRATIONS_INDEX"],
                "flow": OECD_KEI_FLOW,
                "frequency": "M",
                "areas": all_areas,
                "measures": ["TOCAPA"],
                "suffix": ".IX.G45.Y._Z",
                "aggregation": "mean of monthly index levels",
            },
            {
                "concepts": ["OECD_DWELLING_PERMITS_INDEX"],
                "flow": OECD_KEI_FLOW,
                "frequency": "Q",
                "areas": all_areas,
                "measures": ["NODW"],
                "suffix": ".IX.F41.Y._Z",
                "aggregation": "none; quarterly provider observation",
            },
            {
                "concepts": list(OECD_KEI_QUARTER_END_CONCEPTS),
                "flow": OECD_KEI_FLOW,
                "frequency": "M",
                "areas": all_areas,
                "measures": ["MANM", "MABM"],
                "suffix": ".IX._Z.Y._Z",
                "aggregation": "last monthly observation in quarter",
            },
            {
                "concepts": ["OECD_HOURLY_EARNINGS_MANUFACTURING"],
                "flow": OECD_HOURLY_EARNINGS_FLOW,
                "frequency": "Q",
                "areas": all_areas,
                "measures": ["EAR"],
                "suffix": OECD_HOURLY_EARNINGS_KEY_SUFFIX,
                "aggregation": "none; quarterly provider observation",
            },
            {
                "concepts": list(OECD_QSA_ENTRY_OUT.values()),
                "flow": OECD_QSA_FLOW,
                "frequency": "Q",
                "areas": all_areas,
                "measures": ["B6G", "B8G", "B9"],
                "suffix": OECD_QSA_KEY_SUFFIX,
                "aggregation": "none; quarterly provider observation",
            },
            {
                "concepts": [OECD_QNA_GDP_CONCEPT],
                "flow": OECD_QNA_FLOW,
                "frequency": "Q",
                "areas": all_areas,
                "measures": ["B1GQ"],
                "suffix": OECD_QNA_GDP_KEY_SUFFIX,
                "aggregation": "none; quarterly provider observation",
            },
            *[
                {
                    "concepts": [concept],
                    "flow": OECD_ULC_FLOW,
                    "frequency": "Q",
                    "areas": all_areas,
                    "measures": [spec["measure"]],
                    "suffix": spec["key_suffix"][len(f".Q.{spec['measure']}") :],
                    "aggregation": "none; quarterly provider observation",
                }
                for concept, spec in OECD_PDB_QUARTERLY_SERIES.items()
            ],
            {
                "concepts": list(OECD_AHPI_MEASURE_OUT.values()),
                "flow": OECD_AHPI_FLOW,
                "frequency": "Q",
                "areas": all_areas,
                "measures": list(OECD_AHPI_MEASURE_OUT),
                "suffix": ".IX",
                "aggregation": "none; quarterly provider observation",
            },
        ]
        rows: list[CheckRow] = []
        provider_error = ""
        start_quarter = normalise_period(self.start_period, "Q")
        end_quarter = (
            normalise_period(self.end_period, "Q") if self.end_period else None
        )
        for group in groups:
            group_concepts = [code for code in group["concepts"] if code in concepts]
            if not group_concepts:
                continue
            group_areas = list(group["areas"])
            measure_map = (
                {
                    "IRLT": "GOV_BOND_YIELD_LT",
                    "IR3TIB": "MONEY_MARKET_RATE",
                }
                if group["flow"] == OECD_FINMARK_FLOW and "IRLT" in group["measures"]
                else (
                    dict(OECD_AHPI_MEASURE_OUT)
                    if group["flow"] == OECD_AHPI_FLOW
                    else (
                        dict(OECD_KEI_MEASURE_OUT)
                        if group["flow"] == OECD_KEI_FLOW
                        else (
                            {"EAR": "OECD_HOURLY_EARNINGS_MANUFACTURING"}
                            if group["flow"] == OECD_HOURLY_EARNINGS_FLOW
                            else (
                                OECD_QSA_ENTRY_OUT
                                if group["flow"] == OECD_QSA_FLOW
                                else (
                                    {"B1GQ": OECD_QNA_GDP_CONCEPT}
                                    if group["flow"] == OECD_QNA_FLOW
                                    else (
                                        {
                                            spec["measure"]: concept
                                            for concept, spec in OECD_PDB_QUARTERLY_SERIES.items()
                                        }
                                        if group["flow"] == OECD_ULC_FLOW
                                        else {
                                            measure: OECD_MEASURE_OUT[measure]
                                            for measure in group["measures"]
                                        }
                                    )
                                )
                            )
                        )
                    )
                )
            )
            if not group_areas:
                continue
            area_key = "+".join(ISO2_TO_ISO3[area] for area in group_areas)
            if group["flow"] == OECD_HOURLY_EARNINGS_FLOW:
                key = f"{area_key}{group['suffix']}.{group['frequency']}"
            elif group["flow"] in {OECD_QSA_FLOW, OECD_QNA_FLOW}:
                key = f"Q.Y.{area_key}{group['suffix']}"
            elif group["flow"] == OECD_ULC_FLOW:
                key = f"{area_key}.Q.{'+'.join(group['measures'])}{group['suffix']}"
            else:
                key = (
                    f"{area_key}.{group['frequency']}."
                    f"{'+'.join(group['measures'])}{group['suffix']}"
                )
            url = f"{OECD_SDMX_BASE}/data/{group['flow']}/{key}"
            start = self.start_period
            end = self.end_period
            if group["frequency"] == "M":
                start = quarter_to_month(start, last_month=False)
                end = quarter_to_month(end, last_month=True) if end else None
            if end:
                params = {"startPeriod": start, "endPeriod": end}
            else:
                start_period = normalise_period(start, str(group["frequency"]))
                n_observations = max(
                    pd.Period.now(str(group["frequency"])).ordinal
                    - start_period.ordinal
                    + (5 if group["frequency"] == "Q" else 3),
                    1,
                )
                params = {"lastNObservations": str(n_observations)}
            if provider_error:
                payload, status, request_url, detail = None, "", url, provider_error
            else:
                payload, status, request_url, detail = self.request(url, params)
                if status == 429:
                    provider_error = "OECD rate limit returned HTTP 429; remaining grouped requests skipped."
            parsed: list[dict[str, Any]] = []
            if payload is not None:
                if group["flow"] == OECD_QSA_FLOW:
                    parsed = OecdQuarterlyFetcher()._parse_oecd_qsa_response(
                        payload, measure_map
                    )
                elif group["flow"] == OECD_QNA_FLOW:
                    parsed = OecdQuarterlyFetcher()._parse_oecd_qna_gdp_response(
                        payload
                    )
                else:
                    parsed = OecdQuarterlyFetcher()._parse_oecd_response(
                        payload, measure_out=measure_map
                    )
            for concept in group_concepts:
                metadata = OECD_SERIES_METADATA.get(concept, {})
                for area in areas:
                    if area not in group_areas:
                        row = base_row(
                            "OECD", str(group["flow"]), concept, area, metadata
                        )
                        row.status = (
                            "not_in_fetcher_area_set"
                            if area in ISO2_TO_ISO3
                            else "unmapped_area"
                        )
                        row.detail = "Current fetcher area set excludes this area for the dataset."
                        rows.append(row)
                        continue
                    row = base_row("OECD", str(group["flow"]), concept, area, metadata)
                    row.native_frequency = (
                        "Q"
                        if concept in OECD_AHPI_MEASURE_OUT.values()
                        or concept
                        in {
                            "GOV_BOND_YIELD_LT",
                            "MONEY_MARKET_RATE",
                            "OECD_HOURLY_EARNINGS_MANUFACTURING",
                            *OECD_QSA_ENTRY_OUT.values(),
                        }
                        or concept
                        in {"OECD_DWELLING_PERMITS_INDEX", OECD_QNA_GDP_CONCEPT}
                        or concept in OECD_PDB_QUARTERLY_SERIES
                        else "M"
                    )
                    row.request_frequency = str(group["frequency"])
                    row.quarterly_aggregation = str(group["aggregation"])
                    row.request_key = key
                    row.request_url = request_url
                    row.http_status = status
                    if payload is None:
                        if status == 429 or status:
                            row.status = "http_error"
                        else:
                            row.status = (
                                "request_error"
                                if not provider_error
                                else "not_attempted_provider_throttled"
                            )
                        row.detail = detail
                        rows.append(row)
                        continue
                    selected = [
                        item
                        for item in parsed
                        if item.get("REF_AREA") == area
                        and item.get(concept) is not None
                        and _quarter_period(
                            item["TIME_PERIOD"], str(group["frequency"])
                        )
                        >= start_quarter
                        and (
                            end_quarter is None
                            or _quarter_period(
                                item["TIME_PERIOD"], str(group["frequency"])
                            )
                            <= end_quarter
                        )
                    ]
                    periods = sorted(str(item["TIME_PERIOD"]) for item in selected)
                    row.observations = len(selected)
                    row.first_period = periods[0] if periods else ""
                    row.last_period = periods[-1] if periods else ""
                    row.status = "ok" if selected else "no_data"
                    rows.append(row)
        return rows


def base_row(
    provider: str, dataset: str, concept: str, area: str, spec: dict[str, Any]
) -> CheckRow:
    return CheckRow(
        provider=provider,
        dataset=dataset or str(spec.get("flow", "")),
        concept=concept,
        area=area,
        native_frequency="Q",
        request_frequency="Q",
        unit=str(spec.get("unit", "")),
        price_basis=str(spec.get("price_basis", "")),
        seasonal_adjustment=str(spec.get("seasonal_adjustment", "")),
        provider_transformation=str(spec.get("provider_transformation", "")),
        quarterly_aggregation="none; quarterly provider observation",
        request_key="",
        status="pending",
    )


def quarter_to_month(period: str, *, last_month: bool) -> str:
    """Convert ``YYYY-Qn`` to the first or last month in that quarter."""
    year, quarter = period.split("-Q", maxsplit=1)
    month = int(quarter) * 3 if last_month else (int(quarter) - 1) * 3 + 1
    return f"{year}-{month:02d}"


def _quarter_period(value: Any, frequency: str):
    period = normalise_period(str(value), frequency)
    return period.asfreq("Q") if frequency == "M" else period


def not_attempted_row(provider: str, concept: str, area: str) -> CheckRow:
    if provider == "IMF":
        spec = IMF_QUARTERLY_SERIES[concept]
    else:
        spec = OECD_SERIES_METADATA.get(concept, {})
    row = base_row(provider, "", concept, area, spec)
    row.status = "not_attempted_provider_unreachable"
    row.detail = "Skipped after an earlier transport failure; see the provider's first error row."
    return row


def selected_areas(args: argparse.Namespace, provider: str) -> list[str]:
    if args.all_areas:
        mapping = IMF_ISO2_TO_ISO3 if provider == "imf" else ISO2_TO_ISO3
        return sorted(mapping)
    return [area.strip().upper() for area in args.areas.split(",") if area.strip()]


def write_report(rows: list[CheckRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = (
            list(asdict(rows[0]).keys())
            if rows
            else list(CheckRow.__dataclass_fields__)
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--areas",
        default=",".join(DEFAULT_AREAS),
        help="Comma-separated ISO-2 area codes.",
    )
    parser.add_argument(
        "--all-areas",
        action="store_true",
        help="Check every ISO-2 area configured for each provider.",
    )
    parser.add_argument(
        "--start-period",
        default=DEFAULT_START_PERIOD,
        help="First period, e.g. 2015-Q1.",
    )
    parser.add_argument(
        "--end-period", default=None, help="Optional last period, e.g. 2025-Q4."
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="CSV report destination."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=REQUEST_DELAY_SECONDS,
        help="Minimum interval between requests to each provider, seconds.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=TIMEOUT_SECONDS,
        help="HTTP timeout per request, seconds.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=RETRIES,
        help="Retries for transient request failures.",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Ignore HTTP(S)_PROXY environment variables and connect directly.",
    )
    parser.add_argument("--provider", choices=("all", "imf", "oecd"), default="all")
    parser.add_argument(
        "--concepts",
        default=None,
        help="Optional comma-separated concept codes to check instead of every mapping.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.timeout <= 0 or args.retries < 0:
        raise SystemExit(
            "--timeout must be positive and --retries must not be negative."
        )
    checker = MappingChecker(
        args.start_period,
        args.end_period,
        timeout=args.timeout,
        retries=args.retries,
        ignore_proxy=args.no_proxy,
        delay=args.delay,
    )
    rows: list[CheckRow] = []
    requested_concepts = (
        [code.strip() for code in args.concepts.split(",") if code.strip()]
        if args.concepts
        else None
    )
    imf_concepts = list(IMF_QUARTERLY_SERIES)
    if requested_concepts is not None:
        imf_concepts = [
            code for code in requested_concepts if code in IMF_QUARTERLY_SERIES
        ]
        if args.provider == "imf":
            unknown = [
                code for code in requested_concepts if code not in IMF_QUARTERLY_SERIES
            ]
            if unknown:
                raise SystemExit(f"Unknown IMF concepts: {', '.join(unknown)}")
    if args.provider in {"all", "imf"}:
        areas = selected_areas(args, "imf")
        total = sum(
            1 if IMF_QUARTERLY_SERIES[concept].get("global") and areas else len(areas)
            for concept in imf_concepts
        )
        print(
            f"Checking {len(imf_concepts)} IMF mappings across {len(areas)} areas ({total} concept/area checks).",
            flush=True,
        )
        provider_error = ""
        for concept in imf_concepts:
            spec = IMF_QUARTERLY_SERIES[concept]
            test_areas = [areas[0]] if spec.get("global") and areas else areas
            for area in test_areas:
                row = (
                    not_attempted_row("IMF", concept, area)
                    if provider_error
                    else checker.check_imf(concept, area)
                )
                rows.append(row)
                if row.status == "request_error" and not provider_error:
                    provider_error = row.detail or "transport request failed"
                    print(
                        f"IMF transport failed; marking remaining IMF mappings unattempted: {provider_error}",
                        flush=True,
                    )
                if len(rows) % 25 == 0:
                    print(f"Checked {len(rows)} provider mappings...", flush=True)
    if args.provider in {"all", "oecd"}:
        from macropy.config.data.fetchers.oecd.config_oecd_common import (
            OECD_QUARTERLY_OUT_CONCEPTS,
        )

        oecd_concepts = list(OECD_QUARTERLY_OUT_CONCEPTS)
        if requested_concepts is not None:
            oecd_concepts = [
                code
                for code in requested_concepts
                if code in OECD_QUARTERLY_OUT_CONCEPTS
            ]
            if args.provider == "oecd":
                unknown = [
                    code
                    for code in requested_concepts
                    if code not in OECD_QUARTERLY_OUT_CONCEPTS
                ]
                if unknown:
                    raise SystemExit(f"Unknown OECD concepts: {', '.join(unknown)}")
        areas = selected_areas(args, "oecd")
        total = len(oecd_concepts) * len(areas)
        print(
            f"Checking {len(oecd_concepts)} OECD mappings across {len(areas)} areas ({total} concept/area checks).",
            flush=True,
        )
        provider_error = ""
        oecd_rows = checker.check_oecd_batched(oecd_concepts, areas)
        rows.extend(oecd_rows)
        print(
            f"Checked {len(oecd_rows)} OECD concept/area mappings in grouped provider requests.",
            flush=True,
        )
    write_report(rows, args.output)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.status] = counts.get(row.status, 0) + 1
    print(f"Wrote {len(rows)} mapping results to {args.output}")
    print(", ".join(f"{status}={count}" for status, count in sorted(counts.items())))
    return 1 if counts.get("request_error") or counts.get("http_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
