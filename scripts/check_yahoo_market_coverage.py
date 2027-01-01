"""Check configured Yahoo market symbols for recent daily observations.

The sweep is read-only and paced by ``YahooMarketFetcher``. It does not write
to the MacroPy market database or persistent response cache.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from macropy.config.data.fetchers.yahoo.config_yahoo_market import (  # noqa: E402
    MARKET_SERIES,
)
from macropy.data.fetchers.yahoo.fetcher_yahoo_market import (  # noqa: E402
    YahooMarketFetcher,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/development/data/yahoo-market-coverage.csv",
    )
    parser.add_argument(
        "--group",
        choices=("all", "equity", "bond", "sector"),
        default="all",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "macropy-yfinance-coverage",
        help="Writable yfinance cookie/timezone cache folder.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fetcher = YahooMarketFetcher(cache_dir=args.cache_dir)
    specs = [
        spec
        for spec in MARKET_SERIES
        if args.group == "all"
        or (args.group == "sector" and bool(spec.sector))
        or (args.group == "equity" and spec.asset_class == "equity")
        or (args.group == "bond" and spec.asset_class == "bond")
    ]
    rows = []
    for position, spec in enumerate(specs, start=1):
        try:
            panel = fetcher.fetch(spec.provider_symbol, args.start, args.end)
            status = (
                "no_data"
                if panel.empty
                else "insufficient_data" if len(panel) < 10 else "ok"
            )
            detail = (
                "No daily observations in requested window."
                if panel.empty
                else (
                    "Fewer than ten daily observations in requested window."
                    if len(panel) < 10
                    else ""
                )
            )
            first_date = str(panel["date"].min()) if not panel.empty else ""
            last_date = str(panel["date"].max()) if not panel.empty else ""
            observations = len(panel)
        except Exception as error:
            status = "error"
            detail = str(error)
            first_date = ""
            last_date = ""
            observations = 0
        rows.append(
            {
                "series_code": spec.code,
                "provider_symbol": spec.provider_symbol,
                "label": spec.label,
                "asset_class": spec.asset_class,
                "instrument_type": spec.instrument_type,
                "exposure_area": spec.exposure_area,
                "region": spec.region,
                "sector": spec.sector,
                "bond_segment": spec.bond_segment,
                "credit_quality": spec.credit_quality,
                "maturity_band": spec.maturity_band,
                "quote_currency": spec.quote_currency,
                "price_basis": spec.price_basis,
                "start_requested": args.start,
                "end_requested": args.end,
                "status": status,
                "observations": observations,
                "first_period": first_date,
                "last_period": last_date,
                "detail": detail,
            }
        )
        print(
            f"{position}/{len(specs)} {spec.provider_symbol}: {status} "
            f"({observations} rows) {detail}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} Yahoo symbol checks to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
