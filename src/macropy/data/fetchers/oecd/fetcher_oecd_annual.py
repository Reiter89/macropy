"""Annual OECD fetcher and annual-only DataMapper supplement."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

from macropy.config.data.fetchers.oecd.config_oecd_annual import (
    DATAMAPPER_RLTIR_URL,
    OECD_ANNUAL_SOURCE_CONFIG,
)
from macropy.config.data.fetchers.oecd.config_oecd_areas import ISO3_TO_ISO2
from macropy.config.data.fetchers.oecd.config_oecd_common import (
    OECD_REQUEST_DELAY,
)
from macropy.data.core.http import rate_limited_get
from macropy.data.fetchers.oecd.fetcher_oecd_base import OecdFetcherBase

__all__ = ["OecdAnnualFetcher"]

logger = logging.getLogger(__name__)


class OecdAnnualFetcher(OecdFetcherBase):
    """Fetch annual OECD indicators and applicable DataMapper supplements."""

    @property
    def source_config(self):
        return OECD_ANNUAL_SOURCE_CONFIG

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
        """Fetch annual OECD rates and non-OECD DataMapper real yields."""
        rate_concepts = {"GOV_BOND_YIELD_LT", "MONEY_MARKET_RATE"}
        if requested & rate_concepts:
            result = self._fetch_oecd_rates(oecd_areas, start_period, end_period, "A")
        else:
            result = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD"])

        if non_oecd_areas:
            rltir = self._fetch_datamapper_rltir(
                non_oecd_areas, start_period, end_period
            )
            if not rltir.empty:
                result = (
                    rltir
                    if result.empty
                    else result.merge(
                        rltir, on=["REF_AREA", "TIME_PERIOD"], how="outer"
                    )
                )
        return result

    def _fetch_datamapper_rltir(
        self,
        areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch IMF DataMapper ``rltir`` (Real Long-Term Interest Rate).

        Used only for non-OECD countries where no nominal rate source exists.
        Endpoint: :data:`~config_oecd_common.DATAMAPPER_RLTIR_URL`

        Returns a DataFrame with ``REF_AREA`` (ISO-2), ``TIME_PERIOD`` (int),
        and ``REAL_YIELD_LT`` (float, % p.a.).  Returns empty on failure.
        """
        import requests as _requests

        _empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "REAL_YIELD_LT"])

        start_yr = int(start_period) if start_period else None
        end_yr = int(end_period) if end_period else None

        try:
            resp = rate_limited_get(
                _requests,
                "imf",
                DATAMAPPER_RLTIR_URL,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
                min_interval=OECD_REQUEST_DELAY,
                retries=self._retry,
                logger_override=logger,
            )
        except Exception as exc:
            logger.warning("DataMapper rltir: request failed — %s", exc)
            return _empty

        if resp.status_code != 200:
            logger.warning("DataMapper rltir: HTTP %d.", resp.status_code)
            return _empty

        try:
            data = resp.json().get("values", {}).get("rltir", {})
        except Exception as exc:
            logger.warning("DataMapper rltir: parse error — %s", exc)
            return _empty

        if not data:
            logger.warning("DataMapper rltir: empty payload.")
            return _empty

        area_set = set(areas)
        fetched_rows: List[Dict] = []
        for iso3, yr_vals in data.items():
            iso2 = ISO3_TO_ISO2.get(iso3)
            if iso2 is None or iso2 not in area_set:
                continue
            for yr_str, val in yr_vals.items():
                try:
                    yr = int(yr_str)
                except ValueError:
                    continue
                if start_yr is not None and yr < start_yr:
                    continue
                if end_yr is not None and yr > end_yr:
                    continue
                if val is not None:
                    fetched_rows.append(
                        {
                            "REF_AREA": iso2,
                            "TIME_PERIOD": yr,
                            "REAL_YIELD_LT": float(val),
                        }
                    )

        if not fetched_rows:
            logger.debug("DataMapper rltir: no rows for requested areas/periods.")
            return _empty

        df = pd.DataFrame(fetched_rows)
        df["TIME_PERIOD"] = df["TIME_PERIOD"].astype(int)
        df["REAL_YIELD_LT"] = pd.to_numeric(df["REAL_YIELD_LT"], errors="coerce")
        logger.info(
            "DataMapper rltir: %d rows, %d non-OECD countries.",
            len(df),
            df["REF_AREA"].nunique(),
        )
        return df

    def fetch(
        self,
        concepts: Optional[List[str]] = None,
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        if frequency is not None and frequency.upper() != "A":
            raise ValueError("OecdAnnualFetcher supports annual ('A') data only.")
        return super().fetch(
            concepts=concepts,
            ref_areas=ref_areas,
            start_period=start_period,
            end_period=end_period,
            frequency="A",
        )
