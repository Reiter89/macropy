"""Check unconfigured OECD KEI measures by focus area and native frequency.

Uses the OECD SDMX availability endpoint so it does not have to guess the
measure-specific unit, activity, adjustment, and transformation dimensions.
Availability is a screening result; a candidate still needs a concrete data
key and observations before it is added to the fetcher.
"""

from __future__ import annotations

import argparse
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

from macropy.config.data.fetchers.oecd.config_oecd_quarterly import (  # noqa: E402
    OECD_KEI_FLOW,
    OECD_KEI_MEASURE_OUT,
)
from macropy.data.core.http import rate_limited_get  # noqa: E402

BASE_URL = "https://sdmx.oecd.org/public/rest/v2"
FOCUS_AREAS = {
    "US": "USA",
    "DE": "DEU",
    "GB": "GBR",
    "CH": "CHE",
    "JP": "JPN",
    "CN": "CHN",
    "AU": "AUS",
    "IN": "IND",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/development/data/oecd-kei-measure-availability.csv",
    )
    parser.add_argument("--no-proxy", action="store_true")
    return parser.parse_args()


def _measures(payload: dict[str, Any]) -> set[str]:
    constraints = payload.get("data", {}).get("dataConstraints", [])
    values: set[str] = set()
    for constraint in constraints:
        for region in constraint.get("cubeRegions", []):
            for component in region.get("keyValues", []):
                if component.get("id") == "MEASURE":
                    values.update(
                        str(value.get("value", ""))
                        for value in component.get("values", [])
                        if value.get("value")
                    )
    return values


def main() -> int:
    args = parse_args()
    session = requests.Session()
    session.trust_env = not args.no_proxy
    agency, flow, version = OECD_KEI_FLOW.split(",")
    # Use the live DSD/codelist through the structure endpoint; the configured
    # measures are omitted from the candidate availability rows below.
    structure_url = f"{BASE_URL}/structure/dataflow/{agency}/{flow}/{version}"
    response = rate_limited_get(
        session,
        "oecd",
        structure_url,
        params={"references": "descendants"},
        headers={"Accept": "application/json"},
        timeout=args.timeout,
        min_interval=args.delay,
        retries=args.retries,
    )
    response.raise_for_status()
    structure = response.json().get("data", {})
    provider_measures: dict[str, str] = {}
    for codelist in structure.get("codelists", []):
        if codelist.get("id") != "CL_MEASURE":
            continue
        for code in codelist.get("codes", []):
            name = code.get("name", "")
            if isinstance(name, list):
                name = " ".join(str(item.get("value", "")) for item in name)
            provider_measures[str(code.get("id", ""))] = str(name)
    candidates = sorted(set(provider_measures) - set(OECD_KEI_MEASURE_OUT))

    rows: list[dict[str, str]] = []
    for area2, area3 in FOCUS_AREAS.items():
        for frequency in ("Q", "M"):
            key = f"{area3}.{frequency}.*.*.*.*.*"
            url = (
                f"{BASE_URL}/availability/dataflow/{agency}/{flow}/"
                f"{version}/{key}/MEASURE"
            )
            response = rate_limited_get(
                session,
                "oecd",
                url,
                params={"mode": "available"},
                headers={"Accept": "application/json"},
                timeout=args.timeout,
                min_interval=args.delay,
                retries=args.retries,
            )
            response.raise_for_status()
            available = _measures(response.json())
            for measure in candidates:
                rows.append(
                    {
                        "area": area2,
                        "provider_area": area3,
                        "frequency": frequency,
                        "measure": measure,
                        "label": provider_measures.get(measure, ""),
                        "availability": (
                            "available" if measure in available else "not_available"
                        ),
                    }
                )
            print(f"Checked OECD KEI measures for {area2} {frequency}.", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} measure/area/frequency rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
