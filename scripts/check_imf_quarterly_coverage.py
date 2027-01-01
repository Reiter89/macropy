"""Check IMF quarterly concept/area coverage with one grouped request per flow.

The IMF SDMX key accepts ``+`` selectors in each dimension. This checker sends
the union of configured dimension values per dataflow, then matches returned
series to the exact configured concept/area key before recording availability.
Only exact configured combinations count as observations; extra Cartesian
combinations are ignored.

Examples
--------
python scripts/check_imf_quarterly_coverage.py
python scripts/check_imf_quarterly_coverage.py --all-areas
python scripts/check_imf_quarterly_coverage.py --areas US,DE,GB,CH,JP,CN,AU,IN
"""

# Imports below need src/ and the repository root on sys.path for direct script use.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import logging
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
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
from macropy.data.core.periods import normalise_period  # noqa: E402
from scripts.check_quarterly_mappings import (  # noqa: E402
    DEFAULT_AREAS,
    MappingChecker,
    base_row,
    write_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--areas", default=",".join(DEFAULT_AREAS))
    parser.add_argument("--all-areas", action="store_true")
    parser.add_argument("--start-period", default="2015-Q1")
    parser.add_argument("--end-period", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/development/data/imf-quarterly-coverage.csv",
    )
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument(
        "--concepts", default=None, help="Optional comma-separated concept filter."
    )
    return parser.parse_args()


def _response_series(
    payload: Any, xml: bool
) -> list[tuple[tuple[str, ...], list[tuple[str, Any]]]]:
    """Extract ordered series dimension values and period/value pairs."""
    if xml:
        root = ET.fromstring(payload)
        result = []
        for series in root.iter():
            if not series.tag.endswith("Series"):
                continue
            dimensions = tuple(series.attrib.values())
            observations = []
            for obs in series:
                if obs.tag.endswith("Obs"):
                    period = obs.attrib.get("TIME_PERIOD", "")
                    value = obs.attrib.get("OBS_VALUE")
                    if period and value is not None:
                        observations.append((period, value))
            result.append((dimensions, observations))
        return result

    data = payload.get("data", payload)
    structures = data.get("structures", [])
    structure = structures[0] if structures else data.get("structure", {})
    dimensions = structure.get("dimensions", {}).get("series", [])
    observation_dimensions = structure.get("dimensions", {}).get("observation", [])
    if not dimensions or not observation_dimensions:
        return []
    dimension_values = [
        [
            str(value.get("id", value.get("value", "")))
            for value in dim.get("values", [])
        ]
        for dim in dimensions
    ]
    periods = [
        str(value.get("id", value.get("value", "")))
        for value in observation_dimensions[0].get("values", [])
    ]
    datasets = data.get("dataSets", [])
    if not datasets:
        return []
    result = []
    for key, series in datasets[0].get("series", {}).items():
        try:
            indexes = [int(part) for part in key.split(":")]
            values = tuple(
                dimension_values[pos][index] for pos, index in enumerate(indexes)
            )
        except (IndexError, ValueError):
            continue
        observations = []
        for index, value in series.get("observations", {}).items():
            try:
                period = periods[int(index)]
                observation = value[0]
            except (IndexError, TypeError, ValueError):
                continue
            if observation is not None:
                observations.append((period, observation))
        result.append((values, observations))
    return result


def check_grouped_imf(
    checker: MappingChecker,
    concepts: list[str],
    areas: list[str],
) -> list:
    groups: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for concept in concepts:
        spec = IMF_QUARTERLY_SERIES[concept]
        api_version = str(spec.get("api_version", "3.0"))
        group = (
            str(spec.get("agency", "IMF.STA")),
            str(spec["flow"]),
            str(spec.get("flow_version", "latest" if api_version == "2.1" else "+")),
            api_version,
        )
        groups[group].append(concept)

    rows = []
    start = normalise_period(checker.start_period, "Q")
    end = normalise_period(checker.end_period, "Q") if checker.end_period else None
    for (agency, flow, version, api_version), group_concepts in groups.items():
        expected: dict[tuple[str, ...], tuple[str, str, str]] = {}
        dimension_values: list[set[str]] | None = None
        pairs: list[tuple[str, str, str, tuple[str, ...]]] = []
        for concept in group_concepts:
            spec = IMF_QUARTERLY_SERIES[concept]
            query_areas = ["G001"] if spec.get("global") else areas
            for area in query_areas:
                area3 = area if spec.get("global") else IMF_ISO2_TO_ISO3.get(area)
                row = base_row("IMF", str(spec["flow"]), concept, area, spec)
                row.dataset = f"{agency}/{flow}/{version}"
                row.request_frequency = "Q"
                if area3 is None:
                    row.status = "unmapped_area"
                    row.detail = "No IMF ISO-3 mapping for requested area."
                    rows.append(row)
                    continue
                units = spec.get("unit_by_area", {})
                if units and "{unit}" in str(spec["key"]) and area3 not in units:
                    row.status = "no_unit_mapping"
                    row.detail = (
                        "No provider unit/key variant is configured for this area."
                    )
                    rows.append(row)
                    continue
                unit = str(units.get(area3, ""))
                parts = tuple(str(spec["key"]).format(area=area3, unit=unit).split("."))
                previous = expected.get(parts)
                if previous is not None and previous[:2] != (concept, area):
                    raise ValueError(f"Ambiguous configured IMF key: {parts}")
                expected[parts] = (concept, area, unit)
                pairs.append((concept, area, unit, parts))
                if dimension_values is None:
                    dimension_values = [set() for _ in parts]
                if len(parts) != len(dimension_values):
                    raise ValueError(f"Inconsistent dimension count in {flow}.")
                for index, value in enumerate(parts):
                    dimension_values[index].add(value)

        if not pairs or dimension_values is None:
            continue
        key = ".".join("+".join(sorted(values)) for values in dimension_values)
        if api_version == "2.1":
            flow_ref = f"{agency},{flow},{version}"
            url = f"{IMF_QUARTERLY_SDMX21_BASE_URL}/data/{flow_ref}/{key}"
            headers = {"Accept": "*/*"}
        else:
            url = f"{IMF_QUARTERLY_BASE_URL}/data/dataflow/{agency}/{flow}/{version}/{key}"
            headers = None
        params = {"startPeriod": checker.start_period}
        if checker.end_period:
            params["endPeriod"] = checker.end_period
        payload, status, request_url, detail = checker.request(
            url, params, headers=headers
        )
        if payload is None:
            for concept, area, unit, parts in pairs:
                row = base_row(
                    "IMF",
                    f"{agency}/{flow}/{version}",
                    concept,
                    area,
                    IMF_QUARTERLY_SERIES[concept],
                )
                row.request_frequency = "Q"
                row.unit = unit or row.unit
                row.request_key = ".".join(parts)
                row.http_status = status
                row.request_url = request_url
                row.status = "http_error" if status else "request_error"
                row.detail = detail
                rows.append(row)
            logging.getLogger(__name__).warning(
                "IMF grouped query failed for %s: %s", flow, detail
            )
            continue

        matched: dict[tuple[str, str], list[str]] = defaultdict(list)
        is_xml = isinstance(payload, (bytes, bytearray))
        dimension_count = len(next(iter(expected)))
        for dimensions, observations in _response_series(payload, is_xml):
            selected = expected.get(dimensions[:dimension_count])
            if selected is None:
                continue
            concept, area, _unit = selected
            valid_periods = []
            for period, value in observations:
                try:
                    normalized = normalise_period(period, "Q")
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if (
                    numeric != numeric
                    or normalized < start
                    or (end is not None and normalized > end)
                ):
                    continue
                valid_periods.append(str(normalized))
            if valid_periods:
                matched[(concept, area)].extend(valid_periods)

        for concept, area, unit, parts in pairs:
            row = base_row(
                "IMF",
                f"{agency}/{flow}/{version}",
                concept,
                area,
                IMF_QUARTERLY_SERIES[concept],
            )
            row.request_frequency = "Q"
            row.unit = unit or row.unit
            row.request_key = ".".join(parts)
            row.request_url = request_url
            row.http_status = status
            periods = sorted(set(matched.get((concept, area), [])))
            row.observations = len(periods)
            row.first_period = periods[0] if periods else ""
            row.last_period = periods[-1] if periods else ""
            row.status = "ok" if periods else "no_data"
            rows.append(row)
        print(f"Checked IMF {flow}: {len(pairs)} mapped concept/area pairs", flush=True)
    return rows


def main() -> int:
    args = parse_args()
    checker = MappingChecker(
        args.start_period,
        args.end_period,
        timeout=args.timeout,
        retries=args.retries,
        ignore_proxy=args.no_proxy,
        delay=args.delay,
    )
    areas = (
        sorted(IMF_ISO2_TO_ISO3)
        if args.all_areas
        else list(
            dict.fromkeys(
                code.strip().upper() for code in args.areas.split(",") if code.strip()
            )
        )
    )
    concepts = (
        list(IMF_QUARTERLY_SERIES)
        if not args.concepts
        else [code.strip() for code in args.concepts.split(",") if code.strip()]
    )
    unknown = [code for code in concepts if code not in IMF_QUARTERLY_SERIES]
    if unknown:
        raise SystemExit(f"Unknown IMF concepts: {', '.join(unknown)}")
    print(
        f"Checking {len(concepts)} IMF concepts across {len(areas)} areas "
        f"using grouped dataflow requests.",
        flush=True,
    )
    rows = check_grouped_imf(checker, concepts, areas)
    write_report(rows, args.output)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row.status] += 1
    print(f"Wrote {len(rows)} IMF mapping results to {args.output}")
    print(", ".join(f"{status}={count}" for status, count in sorted(counts.items())))
    return 1 if counts.get("request_error") or counts.get("http_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
