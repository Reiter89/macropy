"""OecdFetcher — interest rate data via OECD DF_FINMARK + IMF DataMapper.

Fetches annual government bond yields (``IRLT`` → ``GOV_BOND_YIELD_LT``) and
money market rates (``IR3TIB`` → ``MONEY_MARKET_RATE``) from the OECD
DF_FINMARK SDMX dataset for OECD member countries.

For countries not covered by OECD DF_FINMARK, the IMF DataMapper ``rltir``
indicator (Real Long-Term Interest Rate) is fetched as a direct supplement,
providing ``REAL_YIELD_LT`` without requiring a CPI deflation step.

Output contract
---------------
Returns a tidy DataFrame with:

* ``REF_AREA``           — ISO-2 country code
* ``TIME_PERIOD``        — integer year
* ``GOV_BOND_YIELD_LT``  — nominal 10-yr gov bond yield, % p.a. (OECD countries)
* ``MONEY_MARKET_RATE``  — 3-month interbank rate, % p.a. (OECD countries)
* ``REAL_YIELD_LT``      — real LT yield, % p.a. (non-OECD countries only,
                            from IMF DataMapper rltir)

For OECD countries ``REAL_YIELD_LT`` is derived downstream by
``DerivedIndicators.add_yield_signals()`` as ``GOV_BOND_YIELD_LT − PCPIPCH``,
which uses the most current IMF CPI estimates and avoids the 1-year lag of
the DataMapper dataset.

Example
-------
>>> from macropy.data.fetchers.oecd.fetcher_oecd import OecdFetcher
>>> fetcher = OecdFetcher()
>>> df = fetcher.fetch(
...     ref_areas=["US", "DE", "GB", "JP", "BR"],
...     start_period="1990",
... )
>>> df.columns
Index(['REF_AREA', 'TIME_PERIOD', 'GOV_BOND_YIELD_LT', 'MONEY_MARKET_RATE',
       'REAL_YIELD_LT'])
"""

from __future__ import annotations

import datetime as _dt
from logging import getLogger as setup_logger
from typing import Dict, List, Optional

import pandas as pd

from macropy.config.data.fetchers.oecd.config_oecd import (
    DATAMAPPER_RLTIR_URL,
    ISO2_TO_ISO3,
    ISO3_TO_ISO2,
    OECD_AREAS,
    OECD_CLI_FLOW,
    OECD_CLI_KEY_SUFFIX,
    OECD_CLI_MEASURES,
    OECD_DEFAULT_MEASURES,
    OECD_DEFAULT_OUT_CONCEPTS,
    OECD_FINMARK_FLOW,
    OECD_MEASURE_OUT,
    OECD_RETRY,
    OECD_SDMX_BASE,
    OECD_SHARE_PRICE_MEASURE,
    OECD_SHARE_PRICE_UNIT,
    OECD_SOURCE_CONFIG,
    OECD_TIMEOUT,
)
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.periods import normalise_period, normalise_periods

__all__ = ["OecdFetcher"]

logger = setup_logger(__name__)


class OecdFetcher(BaseFetcher):
    """Fetch annual interest rate data from OECD DF_FINMARK.

    OECD DF_FINMARK covers ~42 countries with nominal bond and money market
    rates.  Non-OECD countries receive real yields from IMF DataMapper where
    available.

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
    ) -> None:
        self._timeout = timeout
        self._retry = retry
        logger.info("OecdFetcher initialised.")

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
        """Fetch annual interest rate data.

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
            logger.warning("OecdFetcher: no ref_areas specified; returning empty.")
            return pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD"] + OECD_DEFAULT_OUT_CONCEPTS
            )

        output_frequency = (frequency or "A").upper()
        if output_frequency not in {"A", "Q"}:
            raise ValueError("OecdFetcher supports annual or quarterly output.")
        oecd_areas = [a for a in areas if a in OECD_AREAS]
        non_oecd_areas = [a for a in areas if a not in OECD_AREAS]

        # -- Nominal rates from OECD DF_FINMARK for OECD countries ----
        result = self._fetch_oecd_rates(
            oecd_areas, start_period, end_period, output_frequency
        )

        requested = set(concepts or OECD_DEFAULT_OUT_CONCEPTS)
        leading = set(OECD_MEASURE_OUT[measure] for measure in OECD_CLI_MEASURES)
        if output_frequency == "Q" and requested & leading:
            result = self._merge_frames(
                result,
                self._fetch_oecd_monthly_indicators(
                    oecd_areas,
                    OECD_CLI_FLOW,
                    OECD_CLI_MEASURES,
                    OECD_CLI_KEY_SUFFIX,
                    start_period,
                    end_period,
                    output_frequency,
                ),
            )
        if output_frequency == "Q" and "SHARE_PRICE_INDEX" in requested:
            result = self._merge_frames(
                result,
                self._fetch_oecd_monthly_indicators(
                    oecd_areas,
                    OECD_FINMARK_FLOW,
                    [OECD_SHARE_PRICE_MEASURE],
                    f".{OECD_SHARE_PRICE_UNIT}.....",
                    start_period,
                    end_period,
                    output_frequency,
                ),
            )

        # -- Real yields from DataMapper for non-OECD countries --------
        if non_oecd_areas and output_frequency == "A":
            rltir_df = self._fetch_datamapper_rltir(
                non_oecd_areas, start_period, end_period
            )
            if not rltir_df.empty:
                if result.empty:
                    result = rltir_df
                else:
                    result = result.merge(
                        rltir_df, on=["REF_AREA", "TIME_PERIOD"], how="outer"
                    )

        result = result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)
        if concepts:
            keep = ["REF_AREA", "TIME_PERIOD"] + [
                c for c in concepts if c in result.columns
            ]
            result = result[keep]
        self.validate_output(result, frequency=output_frequency)
        logger.info(
            "OecdFetcher: %d rows, %d countries, columns=%s.",
            len(result),
            result["REF_AREA"].nunique(),
            sorted(c for c in result.columns if c not in {"REF_AREA", "TIME_PERIOD"}),
        )
        return result

    @staticmethod
    def _merge_frames(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        """Outer-merge two source frames while preserving empty-frame semantics."""
        if left.empty:
            return right
        if right.empty:
            return left
        return left.merge(right, on=["REF_AREA", "TIME_PERIOD"], how="outer")

    def _fetch_oecd_monthly_indicators(
        self,
        areas: List[str],
        flow: str,
        measures: List[str],
        suffix: str,
        start_period: Optional[str],
        end_period: Optional[str],
        output_frequency: str,
    ) -> pd.DataFrame:
        """Fetch OECD monthly indicators and aggregate them to the panel frequency."""
        import requests as _requests

        concepts = [OECD_MEASURE_OUT[measure] for measure in measures]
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
                pd.Period(f"{start.year}-{(start.quarter - 1) * 3 + 1:02d}", freq="M")
                if output_frequency == "Q"
                else pd.Period(f"{start}-01", freq="M")
            )
            # DF_CLI can truncate a multi-measure startPeriod request to one
            # observation. The documented last-N path is stable; filter the
            # returned monthly observations locally below.
            params["lastNObservations"] = str(
                pd.Period.now("M").ordinal - start_month.ordinal + 3
            )
        try:
            response = _requests.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
            )
            if response.status_code != 200:
                logger.warning(
                    "OecdFetcher monthly indicators: HTTP %d.", response.status_code
                )
                return empty
            rows = self._parse_oecd_response(response.json())
        except Exception as exc:
            logger.warning(
                "OecdFetcher monthly indicators: request/parse error â€” %s", exc
            )
            return empty
        if not rows:
            return empty
        monthly = pd.DataFrame(rows)
        monthly["TIME_PERIOD"] = pd.PeriodIndex(monthly["TIME_PERIOD"], freq="M")
        for concept in concepts:
            if concept in monthly:
                monthly[concept] = pd.to_numeric(monthly[concept], errors="coerce")
        monthly["TIME_PERIOD"] = monthly["TIME_PERIOD"].dt.asfreq("Q")
        # Confidence and CLI are monthly state indicators: quarterly means
        # reduce month-end noise. Share prices use the quarter-end observation.
        aggregations = {
            concept: ("last" if concept == "SHARE_PRICE_INDEX" else "mean")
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
            logger.warning("OecdFetcher: no ISO-3 mapping for areas %s.", areas)
            return _empty

        area_key = "+".join(iso3_areas)
        meas_key = "+".join(OECD_DEFAULT_MEASURES)
        url = (
            f"{OECD_SDMX_BASE}/data/{OECD_FINMARK_FLOW}"
            f"/{area_key}.{frequency}.{meas_key}......"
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

        logger.debug("OecdFetcher OECD: GET %s params=%s", url[:120], params)
        try:
            resp = _requests.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.error("OecdFetcher OECD: request error — %s", exc)
            return _empty

        if resp.status_code != 200:
            logger.error("OecdFetcher OECD: HTTP %d.", resp.status_code)
            return _empty

        try:
            rows = self._parse_oecd_response(resp.json())
        except Exception as exc:
            logger.error("OecdFetcher OECD: parse error — %s", exc)
            return _empty

        if not rows:
            logger.warning("OecdFetcher OECD: response parsed but no rows.")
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

    def _parse_oecd_response(self, payload: dict) -> List[Dict]:
        """Parse SDMX 2.1 compact JSON from OECD DF_FINMARK.

        Series are keyed by colon-separated dimension-value indices
        (e.g. ``"3:0:1:0:0:0:0:0:0"``).  Observations are keyed by the
        TIME_PERIOD index.
        """
        from collections import defaultdict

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
            logger.warning("OecdFetcher: REF_AREA or MEASURE dim not found.")
            return rows

        area_values = [v["id"] for v in series_dims[area_pos].get("values", [])]
        meas_values = [v["id"] for v in series_dims[meas_pos].get("values", [])]
        time_values = [v["id"] for v in obs_dim_list[0].get("values", [])]

        out_cols = list(OECD_MEASURE_OUT.values())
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
            col_name = OECD_MEASURE_OUT.get(oecd_m)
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

    def _fetch_datamapper_rltir(
        self,
        areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch IMF DataMapper ``rltir`` (Real Long-Term Interest Rate).

        Used only for non-OECD countries where no nominal rate source exists.
        Endpoint: :data:`~config_oecd.DATAMAPPER_RLTIR_URL`

        Returns a DataFrame with ``REF_AREA`` (ISO-2), ``TIME_PERIOD`` (int),
        and ``REAL_YIELD_LT`` (float, % p.a.).  Returns empty on failure.
        """
        import requests as _requests

        _empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "REAL_YIELD_LT"])

        start_yr = int(start_period) if start_period else None
        end_yr = int(end_period) if end_period else None

        try:
            resp = _requests.get(
                DATAMAPPER_RLTIR_URL,
                headers={"Accept": "application/json"},
                timeout=self._timeout,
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
