"""Inventory live IMF/OECD quarterly SDMX dimensions and codelists.

The script checks current dataflow structure messages (including descendant
codelists) and compares configured provider-key values with each dimension's
enumeration. Requests use the shared five-second provider pacing gate.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from macropy.config.data.config_metadata import INDICATOR_REGISTRY  # noqa: E402
from macropy.config.data.fetchers.imf.config_imf_quarterly import (  # noqa: E402
    IMF_QUARTERLY_SERIES,
)
from macropy.data.core.http import rate_limited_get  # noqa: E402

OECD_STRUCTURE_BASE = "https://sdmx.oecd.org/public/rest/v2/structure/dataflow"
IMF_STRUCTURE_BASE = "https://api.imf.org/external/sdmx/3.0/structure/dataflow"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("all", "imf", "oecd"), default="all")
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/development/data/provider-structure-inventory.csv",
    )
    return parser.parse_args()


def _dimension_key_values(keys: list[str]) -> list[set[str]]:
    values: list[set[str]] | None = None
    for key in keys:
        parts = key.split(".")
        if values is None:
            values = [set() for _ in parts]
        if len(parts) != len(values):
            continue
        for index, part in enumerate(parts):
            if "{area}" in part:
                continue
            values[index].update(value for value in part.split("+") if value)
    return values or []


def _codelist_ref(value: Any) -> tuple[str, str]:
    if isinstance(value, dict):
        value = value.get("ref", value.get("id", ""))
    text = str(value or "")
    body = text.rsplit("=", 1)[-1]
    match = re.search(r":([^:(]+)\(([^)]+)\)$", body)
    if match:
        return match.group(1), match.group(2)
    return body.rsplit(":", 1)[-1], ""


def _configured_flows(provider: str) -> dict[str, dict[str, Any]]:
    flows: dict[str, dict[str, Any]] = {}
    if provider in {"all", "imf"}:
        for _concept, spec in IMF_QUARTERLY_SERIES.items():
            agency = str(spec.get("agency", "IMF.STA"))
            version = str(spec.get("flow_version", "+"))
            flow = str(spec["flow"])
            identity = f"IMF|{agency}|{flow}|{version}"
            details = flows.setdefault(
                identity,
                {
                    "provider": "IMF",
                    "agency": agency,
                    "flow": flow,
                    "version": version,
                    "keys": [],
                },
            )
            units = spec.get("unit_by_area", {})
            if "{unit}" in str(spec["key"]):
                areas = [("{area}", unit) for unit in set(units.values())]
            else:
                area = "G001" if spec.get("global") else "{area}"
                areas = [(area, "")]
            for area, unit in areas:
                details["keys"].append(str(spec["key"]).format(area=area, unit=unit))

    if provider in {"all", "oecd"}:
        table = INDICATOR_REGISTRY.table(frequency="Q")
        table = table[table.source == "OECD"]
        for identity, group in table.groupby("dataset", sort=True):
            pieces = str(identity).split(",")
            if len(pieces) != 3:
                continue
            agency, flow, version = pieces
            identity = f"OECD|{agency}|{flow}|{version}"
            flows[identity] = {
                "provider": "OECD",
                "agency": agency,
                "flow": flow,
                "version": version,
                "keys": [str(value) for value in group.provider_key_template if value],
            }
    return flows


def _url(details: dict[str, Any]) -> str:
    if details["provider"] == "IMF":
        return (
            f"{IMF_STRUCTURE_BASE}/{details['agency']}/"
            f"{details['flow']}/{details['version']}"
        )
    return (
        f"{OECD_STRUCTURE_BASE}/{details['agency']}/"
        f"{details['flow']}/{details['version']}"
    )


def _extract_dimensions(
    data: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[str]]]:
    structures = data.get("dataStructures", [])
    if not structures:
        return [], {}
    components = structures[0].get("dataStructureComponents", {})
    dimension_list = components.get("dimensionList", {})
    dimensions = sorted(
        dimension_list.get("dimensions", []),
        key=lambda item: int(item.get("position", 0)),
    )
    codelists: dict[tuple[str, str], list[str]] = {}
    for codelist in data.get("codelists", []):
        key = (str(codelist.get("id", "")), str(codelist.get("version", "")))
        codelists[key] = [str(item.get("id", "")) for item in codelist.get("codes", [])]
    return dimensions, codelists


def _resolve_codelist(
    dimension: str,
    reference: Any,
    selected: list[str],
    codelists: dict[tuple[str, str], list[str]],
) -> tuple[str, str, list[str], str]:
    codelist_id, version = _codelist_ref(reference)
    direct = codelists.get((codelist_id, version), [])
    if not direct and codelist_id:
        direct = next(
            (values for (code, _), values in codelists.items() if code == codelist_id),
            [],
        )
    if direct:
        return codelist_id, version, direct, "dataflow dimension reference"

    available = [
        (code, ver, values)
        for (code, ver), values in codelists.items()
        if selected and set(selected).issubset(values)
    ]
    dim = dimension.upper()
    hints = {
        "COUNTRY": ("CL_MFS_COUNTRY", "CL_COUNTRY", "CL_AREA"),
        "REF_AREA": ("CL_AREA", "CL_COUNTRY"),
        "FREQUENCY": ("CL_FREQ",),
        "FREQ": ("CL_FREQ",),
        "UNIT": ("CL_UNIT",),
        "UNIT_MEASURE": ("CL_UNIT_MEASURE",),
        "TYPE_OF_TRANSFORMATION": (
            "CL_MFS_TYPE_OF_TRANSFORMATION",
            "CL_TRANSFORMATION",
        ),
        "TRANSFORMATION": ("CL_TRANSFORMATION", "CL_MFS_TYPE_OF_TRANSFORMATION"),
        "DATA_TRANSFORMATION": ("CL_TRANSFORMATION",),
        "ADJUSTMENT": ("CL_ADJUSTMENT", "CL_S_ADJUSTMENT", "CL_MFS_FR_ADJ"),
        "SEASONAL_ADJUSTMENT": ("CL_S_ADJUSTMENT",),
    }
    for hinted in hints.get(dim, ()):
        found = next((item for item in available if item[0] == hinted), None)
        if found:
            return found[0], found[1], found[2], "configured-value membership"
    if dim == "INDICATOR":
        candidates = [item for item in available if "INDICATOR" in item[0]]
        if candidates:
            found = min(candidates, key=lambda item: (len(item[2]), item[0]))
            return found[0], found[1], found[2], "configured-value membership"
    if available:
        found = min(available, key=lambda item: (len(item[2]), item[0]))
        return found[0], found[1], found[2], "configured-value membership"
    return codelist_id, version, [], "enumeration not exposed"


def inventory() -> int:
    args = parse_args()
    session = requests.Session()
    session.trust_env = not args.no_proxy
    flows = _configured_flows(args.provider)
    rows: list[dict[str, Any]] = []
    for index, (identity, details) in enumerate(sorted(flows.items()), start=1):
        url = _url(details)
        try:
            response = rate_limited_get(
                session,
                details["provider"].lower(),
                url,
                params={"references": "descendants"},
                timeout=args.timeout,
                min_interval=args.delay,
                retries=args.retries,
            )
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data", payload)
            dimensions, codelists = _extract_dimensions(data)
            if not dimensions:
                raise ValueError(
                    "Structure response did not include dataflow dimensions."
                )
            selected = _dimension_key_values(details["keys"])
            if len(selected) != len(dimensions):
                raise ValueError(
                    f"Configured key dimension count {len(selected)} does not match "
                    f"provider structure count {len(dimensions)}."
                )
            for index_dim, dimension in enumerate(dimensions):
                ref = dimension.get("localRepresentation", {}).get("enumeration", "")
                selected_values = sorted(selected[index_dim])
                codelist_id, version, codes, verification = _resolve_codelist(
                    str(dimension.get("id", "")), ref, selected_values, codelists
                )
                invalid = (
                    [value for value in selected_values if value not in set(codes)]
                    if codes
                    else []
                )
                status = (
                    "not_selected_in_key"
                    if not selected_values
                    else (
                        "ok"
                        if codes and not invalid
                        else (
                            "configured_values_not_in_codelist"
                            if invalid
                            else "no_codelist_for_dimension"
                        )
                    )
                )
                rows.append(
                    {
                        "provider": details["provider"],
                        "dataflow": identity.split("|", 1)[1],
                        "dimension_order": index_dim + 1,
                        "dimension": dimension.get("id", ""),
                        "codelist": codelist_id,
                        "codelist_version": version,
                        "provider_code_count": len(codes),
                        "provider_values": "+".join(codes),
                        "configured_values": "+".join(selected_values),
                        "configured_value_count": len(selected_values),
                        "unrecognized_configured_values": "+".join(invalid),
                        "verification_method": verification,
                        "status": status,
                        "detail": "",
                    }
                )
            print(f"Inventoried {identity}", flush=True)
        except Exception as exc:
            rows.append(
                {
                    "provider": details["provider"],
                    "dataflow": identity.split("|", 1)[1],
                    "dimension_order": "",
                    "dimension": "",
                    "codelist": "",
                    "codelist_version": "",
                    "provider_code_count": 0,
                    "provider_values": "",
                    "configured_values": "",
                    "configured_value_count": 0,
                    "unrecognized_configured_values": "",
                    "status": "request_or_parse_error",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"Structure inventory failed for {identity}: {exc}", flush=True)
        if index % 5 == 0:
            print(f"Completed {index}/{len(flows)} dataflows", flush=True)
    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    counts = output.status.value_counts().to_dict()
    print(f"Wrote {len(output)} structure rows to {args.output}")
    print(f"Flows: {len(flows)}; statuses: {counts}")
    return int(any(status not in {"ok", "not_selected_in_key"} for status in counts))


if __name__ == "__main__":
    raise SystemExit(inventory())
