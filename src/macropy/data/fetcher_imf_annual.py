"""IMF economic data fetcher using the IMF SDMX 3.0 REST API.

This module provides :class:`ImfAnnualFetcher`, a thin REST client for retrieving
IMF economic data and returning it as a tidy
:class:`pandas.DataFrame`.

SDMX version
------------
The fetcher targets the **SDMX 3.0** endpoint exclusively::

    https://api.imf.org/external/sdmx/3.0

This is a strict superset of the previous SDMX 2.1 data — it exposes all 145
IMF indicators, including level series (``NGDP_R``, ``PCPI``), external-debt
breakdowns, financial-account components, and ~82 commodity price benchmarks
that are absent from the 2.1 endpoint.

Global vs country-specific indicators
--------------------------------------
Most IMF indicators are reported per country (ISO-3 codes).  Commodity price
benchmarks and two aggregate macro series (``NGDP_RPCHMK``, ``TRADEPCH``) are
published under the IMF World aggregate country code ``G001`` only.  The
fetcher detects these automatically (via
:data:`~macropy.config.config_economic_imf_annual.IMF_GLOBAL_INDICATOR_CODES`)
and routes them to a separate ``G001`` query, then broadcasts the result onto
every requested country row.

IMF specifics
-------------
* IMF is an **annual** dataset.  The frequency dimension is always ``"A"``.
* Key dimensions: ``COUNTRY``, ``INDICATOR``, ``FREQUENCY``.
* Country codes follow ISO alpha-3 in the SDMX API; the fetcher accepts
  ISO alpha-2 and converts internally.

Typical usage
-------------
>>> from macropy.data import ImfAnnualFetcher
>>> imf = ImfAnnualFetcher()
>>> df = imf.fetch(
...     concepts=["NGDP_RPCH", "PCPIPCH", "POILBRE"],
...     ref_areas=["US", "DE", "FR"],
...     start_period="2000",
... )
>>> df.head()
"""

from __future__ import annotations

from datetime import datetime
from logging import getLogger as setup_logger
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from macropy.config.config_economic_imf_annual import (
    IMF_ALL_INDICATORS,
    IMF_BATCH_SIZE,
    IMF_DATASET_ID,
    IMF_DEFAULT_FREQUENCY,
    IMF_DEFAULT_PARAMS,
    IMF_FORECAST_LAG,
    IMF_GLOBAL_INDICATOR_CODES,
    IMF_SOURCE_CONFIG,
    IMF_SOURCE_ID,
)
from macropy.config.config_economic_schema import DECIMAL_PLACES
from macropy.data.base_fetcher import BaseFetcher
from macropy.groups import resolve_areas

__all__ = ["ImfAnnualFetcher"]

logger = setup_logger(__name__)

_DECIMAL: int = DECIMAL_PLACES
_GLOBAL_CODES: frozenset = frozenset(IMF_GLOBAL_INDICATOR_CODES)


class ImfAnnualFetcher(BaseFetcher):
    """Fetch and parse IMF economic data via SDMX 3.0.

    All data is retrieved from the IMF SDMX 3.0 REST API.  No local sdmx
    library client is used; HTTP requests are made directly via *requests*.
    """

    def __init__(self) -> None:
        logger.info(
            "ImfAnnualFetcher initialised (source=%s, dataset=%s).",
            IMF_SOURCE_ID,
            IMF_DATASET_ID,
        )

    @property
    def source_name(self) -> str:
        return "IMF"

    @property
    def source_config(self):
        return IMF_SOURCE_CONFIG

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(
        self,
        concepts: Sequence[str],
        ref_areas: Sequence[str],
        start_period: str = IMF_DEFAULT_PARAMS["startPeriod"],
        end_period: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """Fetch IMF data and return a wide DataFrame.

        Parameters
        ----------
        concepts:
            SDMX CONCEPT codes to retrieve (e.g. ``["NGDP_RPCH", "POILBRE"]``).
            Global indicators (commodity prices, ``NGDP_RPCHMK``, ``TRADEPCH``)
            are fetched from the IMF World aggregate and broadcast to every
            country row automatically.
            See :data:`~macropy.config.config_economic_imf_annual.IMF_ALL_INDICATORS`
            for all documented codes.
        ref_areas:
            IMF REF_AREA codes for the countries of interest (e.g.
            ``["US", "DE"]``).  ISO alpha-2, group names, or comma-separated
            strings are all accepted.
        start_period:
            Earliest year to retrieve (e.g. ``"1980"``).
        end_period:
            Latest year to retrieve.  ``None`` returns all available data
            including IMF projections.
        extra_params:
            Additional key-value pairs forwarded to the SDMX query
            (e.g. ``{"updatedAfter": "2024-01-01"}``).

        Returns
        -------
        pandas.DataFrame
            Wide frame with columns ``REF_AREA``, ``TIME_PERIOD``,
            ``is_forecast``, and one column per requested CONCEPT.

        Raises
        ------
        ValueError
            If *concepts* or *ref_areas* are empty.
        """
        if not concepts:
            raise ValueError("'concepts' must not be empty.")
        if not ref_areas:
            raise ValueError("'ref_areas' must not be empty.")

        ref_areas = (
            resolve_areas(ref_areas)
            if isinstance(ref_areas, (str, list))
            else list(ref_areas)
        )

        logger.info(
            "Fetching IMF data: concepts=%s, ref_areas=%s, start=%s.",
            list(concepts),
            list(ref_areas),
            start_period,
        )

        df = self._fetch_sdmx(
            concepts=list(concepts),
            ref_areas=list(ref_areas),
            start_period=start_period,
            end_period=end_period,
        )

        logger.info("IMF fetch complete: %d rows returned.", len(df))
        self.validate_output(df)
        return df

    def get_dimensions(self) -> List[str]:
        """Return the canonical IMF dimension names.

        Returns
        -------
        list of str
            Canonical dimension IDs for the IMF dataset.
        """
        return ["REF_AREA", "CONCEPT", "FREQ"]

    def get_countries(self) -> Dict[str, str]:
        """Return the ISO-2 → ISO-3 country code mapping used internally.

        Returns
        -------
        dict
            ``{ISO2: ISO3}`` for every country code known to the fetcher.
        """
        return dict(self._ISO2_TO_ISO3)

    @property
    def indicators(self) -> Dict[str, str]:
        """Known IMF indicator codes and their labels (from config).

        Returns
        -------
        dict
            ``{concept_code: label}`` mapping from
            :data:`~macropy.config.config_economic_imf_annual.IMF_ALL_INDICATORS`.
        """
        return dict(IMF_ALL_INDICATORS)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    _SDMX_BASE: str = "https://api.imf.org/external/sdmx/3.0"
    _IMF_AGENCY: str = "IMF.RES"
    _IMF_DATAFLOW: str = "WEO"

    # Compact ISO-2 → ISO-3 mapping for all country codes used in IMF groups.
    _ISO2_TO_ISO3: Dict[str, str] = {
        "AF": "AFG",
        "AL": "ALB",
        "DZ": "DZA",
        "AD": "AND",
        "AO": "AGO",
        "AG": "ATG",
        "AR": "ARG",
        "AM": "ARM",
        "AW": "ABW",
        "AU": "AUS",
        "AT": "AUT",
        "AZ": "AZE",
        "BS": "BHS",
        "BH": "BHR",
        "BD": "BGD",
        "BB": "BRB",
        "BY": "BLR",
        "BE": "BEL",
        "BZ": "BLZ",
        "BJ": "BEN",
        "BT": "BTN",
        "BO": "BOL",
        "BA": "BIH",
        "BW": "BWA",
        "BR": "BRA",
        "BN": "BRN",
        "BG": "BGR",
        "BF": "BFA",
        "BI": "BDI",
        "CV": "CPV",
        "KH": "KHM",
        "CM": "CMR",
        "CA": "CAN",
        "CF": "CAF",
        "TD": "TCD",
        "CL": "CHL",
        "CN": "CHN",
        "CO": "COL",
        "KM": "COM",
        "CG": "COG",
        "CR": "CRI",
        "HR": "HRV",
        "CY": "CYP",
        "CZ": "CZE",
        "DK": "DNK",
        "DJ": "DJI",
        "DO": "DOM",
        "EC": "ECU",
        "EG": "EGY",
        "SV": "SLV",
        "GQ": "GNQ",
        "ER": "ERI",
        "EE": "EST",
        "SZ": "SWZ",
        "ET": "ETH",
        "FJ": "FJI",
        "FI": "FIN",
        "FR": "FRA",
        "GA": "GAB",
        "GM": "GMB",
        "GE": "GEO",
        "DE": "DEU",
        "GH": "GHA",
        "GR": "GRC",
        "GD": "GRD",
        "GT": "GTM",
        "GN": "GIN",
        "GW": "GNB",
        "GY": "GUY",
        "HT": "HTI",
        "HN": "HND",
        "HK": "HKG",
        "HU": "HUN",
        "IS": "ISL",
        "IN": "IND",
        "ID": "IDN",
        "IR": "IRN",
        "IQ": "IRQ",
        "IE": "IRL",
        "IL": "ISR",
        "IT": "ITA",
        "JM": "JAM",
        "JP": "JPN",
        "JO": "JOR",
        "KZ": "KAZ",
        "KE": "KEN",
        "KI": "KIR",
        "KR": "KOR",
        "KW": "KWT",
        "KG": "KGZ",
        "LA": "LAO",
        "LV": "LVA",
        "LB": "LBN",
        "LS": "LSO",
        "LR": "LBR",
        "LY": "LBY",
        "LI": "LIE",
        "LT": "LTU",
        "LU": "LUX",
        "MG": "MDG",
        "MW": "MWI",
        "MY": "MYS",
        "MV": "MDV",
        "ML": "MLI",
        "MT": "MLT",
        "MH": "MHL",
        "MR": "MRT",
        "MU": "MUS",
        "MX": "MEX",
        "FM": "FSM",
        "MD": "MDA",
        "MC": "MCO",
        "MN": "MNG",
        "ME": "MNE",
        "MA": "MAR",
        "MZ": "MOZ",
        "MM": "MMR",
        "NA": "NAM",
        "NR": "NRU",
        "NP": "NPL",
        "NL": "NLD",
        "NZ": "NZL",
        "NI": "NIC",
        "NE": "NER",
        "NG": "NGA",
        "MK": "MKD",
        "NO": "NOR",
        "OM": "OMN",
        "PK": "PAK",
        "PW": "PLW",
        "PA": "PAN",
        "PG": "PNG",
        "PY": "PRY",
        "PE": "PER",
        "PH": "PHL",
        "PL": "POL",
        "PT": "PRT",
        "PR": "PRI",
        "QA": "QAT",
        "RO": "ROU",
        "RU": "RUS",
        "RW": "RWA",
        "WS": "WSM",
        "SM": "SMR",
        "ST": "STP",
        "SA": "SAU",
        "SN": "SEN",
        "RS": "SRB",
        "SC": "SYC",
        "SL": "SLE",
        "SG": "SGP",
        "SK": "SVK",
        "SI": "SVN",
        "SB": "SLB",
        "SO": "SOM",
        "ZA": "ZAF",
        "SS": "SSD",
        "ES": "ESP",
        "LK": "LKA",
        "SD": "SDN",
        "SR": "SUR",
        "SE": "SWE",
        "CH": "CHE",
        "SY": "SYR",
        "TW": "TWN",
        "TJ": "TJK",
        "TZ": "TZA",
        "TH": "THA",
        "TL": "TLS",
        "TG": "TGO",
        "TO": "TON",
        "TT": "TTO",
        "TN": "TUN",
        "TR": "TUR",
        "TM": "TKM",
        "TV": "TUV",
        "UG": "UGA",
        "UA": "UKR",
        "AE": "ARE",
        "GB": "GBR",
        "US": "USA",
        "UY": "URY",
        "UZ": "UZB",
        "VU": "VUT",
        "VE": "VEN",
        "VN": "VNM",
        "YE": "YEM",
        "ZM": "ZMB",
        "ZW": "ZWE",
        "XK": "XKX",
        "CI": "CIV",
        "CU": "CUB",
    }

    def _fetch_sdmx(
        self,
        concepts: List[str],
        ref_areas: List[str],
        start_period: str,
        end_period: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch IMF data from the IMF SDMX 3.0 API.

        Splits *concepts* into **country-specific** and **global** sets:

        * Country-specific concepts (the majority of IMF indicators) are
          queried using the ISO-3 codes of the requested countries.
        * Global concepts
          (:data:`~macropy.config.config_economic_imf_annual.IMF_GLOBAL_INDICATOR_CODES`)
          — all commodity price benchmarks plus ``NGDP_RPCHMK`` and
          ``TRADEPCH`` — exist only under the IMF World aggregate country
          code ``G001``.  They are fetched separately and then broadcast
          (joined on ``TIME_PERIOD``) onto every country row in the result.

        Parameters
        ----------
        concepts:
            IMF indicator codes.
        ref_areas:
            ISO-2 country codes.
        start_period:
            Earliest year (e.g. ``"1990"``).
        end_period:
            Latest year.  ``None`` returns all available years including
            IMF projections.
        """
        import requests

        # Partition into country-specific vs global-only concepts.
        country_concepts = [c for c in concepts if c not in _GLOBAL_CODES]
        global_concepts = [c for c in concepts if c in _GLOBAL_CODES]

        # Convert ISO-2 → ISO-3 (SDMX IMF uses ISO-3 country codes).
        iso3_map: Dict[str, str] = {}  # iso3 → iso2
        unknown: List[str] = []
        for code in ref_areas:
            iso3 = self._ISO2_TO_ISO3.get(code)
            if iso3:
                iso3_map[iso3] = code
            else:
                unknown.append(code)
        if unknown:
            logger.warning("Unknown ISO-2 codes (skipped): %s", unknown)
        if not iso3_map and country_concepts:
            logger.warning("No valid country codes to fetch.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "is_forecast"])

        # IMF convention: years >= projection_start are IMF projections.
        _projection_start = datetime.now().year - IMF_FORECAST_LAG

        # ----------------------------------------------------------------
        # Shared helper: execute batched SDMX 3.0 REST calls
        # ----------------------------------------------------------------
        def _query_batched(
            country_key: str, indicator_list: List[str]
        ) -> List[Dict[str, Any]]:
            """Issue batched requests and return a flat list of row dicts."""
            rows: List[Dict[str, Any]] = []
            _BATCH_SIZE = IMF_BATCH_SIZE
            for batch_start in range(0, len(indicator_list), _BATCH_SIZE):
                batch = indicator_list[batch_start : batch_start + _BATCH_SIZE]
                indicator_key = "+".join(batch)
                key = f"{country_key}.{indicator_key}.{IMF_DEFAULT_FREQUENCY}"
                url = (
                    f"{self._SDMX_BASE}/data/dataflow/"
                    f"{self._IMF_AGENCY}/{self._IMF_DATAFLOW}/+/{key}"
                )
                params: Dict[str, Any] = {}
                if end_period:
                    params["endPeriod"] = end_period

                logger.debug("SDMX IMF fetch: %s params=%s", url, params)
                try:
                    resp = requests.get(url, params=params, timeout=120)
                    resp.raise_for_status()
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "SDMX IMF HTTP error for batch %s (status=%s): %s",
                        batch,
                        getattr(getattr(exc, "response", None), "status_code", "?"),
                        exc,
                    )
                    continue
                try:
                    payload = resp.json()
                except Exception:
                    logger.error(
                        "SDMX IMF: response is not JSON for batch %s "
                        "(Content-Type=%s, first 200 chars: %r)",
                        batch,
                        resp.headers.get("Content-Type", "?"),
                        resp.text[:200],
                    )
                    continue

                data_node = payload.get("data", payload)
                datasets = data_node.get("dataSets", [])
                structures = data_node.get("structures") or (
                    [payload.get("structure")] if payload.get("structure") else []
                )
                if not datasets or not structures:
                    logger.warning("SDMX IMF: empty response for batch %s", batch)
                    continue

                struct = structures[0]
                if not isinstance(struct, dict):
                    logger.warning(
                        "SDMX IMF: unexpected structure type for batch %s", batch
                    )
                    continue
                dims = struct.get("dimensions", {})
                series_dims = dims.get("series", [])
                obs_dims = dims.get("observation", [])
                if len(series_dims) < 2 or not obs_dims:
                    logger.warning(
                        "SDMX IMF: unexpected dimension structure for batch %s", batch
                    )
                    continue

                country_values = series_dims[0].get("values", [])
                indicator_values = series_dims[1].get("values", [])
                time_values = obs_dims[0].get("values", [])  # {"value": "1980"}

                for series_key, series_data in datasets[0].get("series", {}).items():
                    try:
                        parts = series_key.split(":")
                        c_idx, i_idx = int(parts[0]), int(parts[1])
                    except (IndexError, ValueError):
                        continue
                    if c_idx >= len(country_values) or i_idx >= len(indicator_values):
                        continue

                    iso3 = country_values[c_idx]["id"]
                    indicator = indicator_values[i_idx]["id"]

                    for time_pos_str, obs_list in series_data.get(
                        "observations", {}
                    ).items():
                        try:
                            t_pos = int(time_pos_str)
                            yr_str = time_values[t_pos]["value"]
                            yr = int(yr_str)
                        except (IndexError, ValueError, KeyError):
                            continue
                        value = obs_list[0] if obs_list else None
                        if yr < int(start_period):
                            continue
                        if end_period and yr > int(end_period):
                            continue
                        rows.append(
                            {
                                "_iso3": iso3,
                                "CONCEPT": indicator,
                                "TIME_PERIOD": yr_str,
                                "value": value,
                                "is_forecast": yr >= _projection_start,
                            }
                        )
            return rows

        # ----------------------------------------------------------------
        # Fetch country-specific indicators
        # ----------------------------------------------------------------
        all_rows: List[Dict[str, Any]] = []
        if country_concepts and iso3_map:
            country_key = "+".join(iso3_map.keys())
            raw = _query_batched(country_key, country_concepts)
            for r in raw:
                iso3 = r.pop("_iso3")
                r["REF_AREA"] = iso3_map.get(iso3, iso3)
            all_rows.extend(raw)

        # ----------------------------------------------------------------
        # Fetch global indicators (G001) and broadcast to all countries
        # ----------------------------------------------------------------
        if global_concepts:
            global_rows = _query_batched("G001", global_concepts)
            # Drop _iso3 (will be "G001"); broadcast value to every country.
            ref_area_list = [iso3_map[i] for i in iso3_map]  # iso2 list
            for r in global_rows:
                r.pop("_iso3")
                for ref_area in ref_area_list:
                    all_rows.append({**r, "REF_AREA": ref_area})

        if not all_rows:
            logger.warning(
                "SDMX IMF returned no rows for concepts=%s, ref_areas=%s.",
                concepts,
                ref_areas,
            )
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "is_forecast"])

        df = pd.DataFrame(all_rows)
        df["value"] = pd.to_numeric(df["value"], errors="coerce").round(_DECIMAL)
        return self._to_wide(df)

    # ------------------------------------------------------------------
    # Wide-format helper
    # ------------------------------------------------------------------

    def _to_wide(self, long_df: pd.DataFrame) -> pd.DataFrame:
        """Pivot a long-form (CONCEPT, value) DataFrame to wide format.

        The ``is_forecast`` flag is computed per row: a row is a forecast if
        *all* observations for that (REF_AREA, TIME_PERIOD) pair are forecasts.
        If the long frame already carries an ``is_forecast`` column we use it
        directly; otherwise the column is set to False.
        """
        if long_df.empty:
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "is_forecast"])

        # Preserve is_forecast before pivoting
        if "is_forecast" in long_df.columns:
            forecast_flag = (
                long_df.groupby(["REF_AREA", "TIME_PERIOD"])["is_forecast"]
                .any()
                .reset_index()
            )
        else:
            forecast_flag = None

        wide = long_df.pivot_table(
            index=["REF_AREA", "TIME_PERIOD"],
            columns="CONCEPT",
            values="value",
            aggfunc="first",
        ).reset_index()
        wide.columns.name = None

        if forecast_flag is not None:
            wide = wide.merge(forecast_flag, on=["REF_AREA", "TIME_PERIOD"], how="left")
        else:
            wide["is_forecast"] = False

        wide["TIME_PERIOD"] = pd.to_numeric(
            wide["TIME_PERIOD"], errors="coerce"
        ).astype("Int64")
        return wide
