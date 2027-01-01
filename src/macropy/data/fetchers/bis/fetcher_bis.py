"""BIS fetchers — central bank policy rates, credit, and financial conditions.

Contains five fetcher classes backed by the BIS SDMX REST API v2:

- :class:`BisPolicyRateFetcher`       — central bank policy rates (WS_CBPOL)
- :class:`BisCreditFetcher`        — credit-to-GDP ratio and Basel III gap (WS_CREDIT_GAP)
- :class:`BisDebtServiceFetcher`   — private sector debt service ratios (WS_DSR)
- :class:`BisPropertyPriceFetcher` — real residential property prices (WS_SPP)
- :class:`BisEerFetcher`           — real effective exchange rates (WS_EER)

Data source
-----------
BIS SDMX REST API v2 (no API key needed)::

    https://stats.bis.org/api/v2/data/dataflow/{agency}/{resource}/{version}/{key}

Requires ``Accept: application/vnd.sdmx.data+json;version=2.1.0``.

Notes
-----
* BIS v2 returns SDMX 2.1 JSON. The response parser accepts either a singular
  ``structure`` object or a ``structures`` list.
* The BIS WS_SPP dataset (previously 10Y-3M sovereign yield spreads) was
  restructured in 2025 to cover residential property prices.  WS_CBPOL is
  used instead for the monetary-cycle indicator.
* The BIS WS_TC dataset ("Total Credit") was removed in 2025.  Its
  replacement WS_CREDIT_GAP (CG_DTYPE=A) is used for the credit indicator.
"""

from __future__ import annotations

import time
from logging import getLogger as setup_logger
from typing import Dict, List, Optional

import pandas as pd

from macropy.config.data.fetchers.bis.config_bis import (
    BIS_BASE_URL,
    BIS_BATCH_SIZE,
    BIS_CONCEPT_ROUTER,
    BIS_CONCEPTS,
    BIS_SOURCE_CONFIG,
    CREDIT_CONCEPT,
    CREDIT_FLOW,
    CREDIT_GAP_CONCEPT,
    CREDIT_GAP_KEY_TEMPLATE,
    CREDIT_KEY_TEMPLATE,
    CREDIT_SUPPORTED_AREAS,
    DSR_CONCEPT,
    DSR_CONCEPT_BORROWER,
    DSR_FLOW,
    DSR_KEY_TEMPLATE,
    DSR_SUPPORTED_AREAS,
    EER_CONCEPT,
    EER_CONCEPT_TYPE,
    EER_FLOW,
    EER_KEY_TEMPLATE,
    EER_SUPPORTED_AREAS,
    POLICY_RATE_CONCEPT,
    POLICY_RATE_EURO_AREA_MEMBERS,
    POLICY_RATE_FLOW,
    POLICY_RATE_SUPPORTED_AREAS,
    SPP_CONCEPT,
    SPP_CONCEPT_VALUE,
    SPP_FLOW,
    SPP_KEY_TEMPLATE,
    SPP_SUPPORTED_AREAS,
)
from macropy.data.core.base_fetcher import BaseFetcher

__all__ = [
    "BisFetcher",
    "BisPolicyRateFetcher",
    "BisCreditFetcher",
    "BisDebtServiceFetcher",
    "BisPropertyPriceFetcher",
    "BisEerFetcher",
]

logger = setup_logger(__name__)


def _data_query_url(flow: str, key: str) -> str:
    """Build a BIS v2 dataflow query URL from a BIS flow identifier."""
    try:
        agency, resource, version = flow.split(",", maxsplit=2)
    except ValueError as error:
        raise ValueError(f"Invalid BIS flow identifier: {flow!r}") from error
    return f"{BIS_BASE_URL}/data/dataflow/{agency}/{resource}/{version}/{key}"


def _time_period_params(
    start_period: Optional[str],
    end_period: Optional[str],
    *,
    start_suffix: str,
    end_suffix: str,
) -> dict[str, str]:
    """Build standard SDMX REST component filters for TIME_PERIOD."""
    bounds = []
    if start_period:
        bounds.append(f"ge:{start_period}{start_suffix}")
    if end_period:
        bounds.append(f"le:{end_period}{end_suffix}")
    return {"c[TIME_PERIOD]": "+".join(bounds)} if bounds else {}


# ============================================================================
# Shared HTTP mixin
# ============================================================================


class _BisHttpMixin:
    _retry: int
    _timeout: int

    """Single ``_get_with_retry`` for all BIS fetcher classes.

    Concrete classes must set ``self._timeout`` and ``self._retry`` in
    ``__init__``. The BIS SDMX v2 API requires an explicit Accept header;
    ``Accept: */*`` (the default) returns HTTP 406.
    """

    def _get_with_retry(self, url: str, params: dict):
        """GET with exponential back-off.  Returns ``requests.Response`` or ``None``."""
        import requests

        _headers = {"Accept": "application/vnd.sdmx.data+json;version=2.1.0"}
        name = type(self).__name__
        for attempt in range(self._retry + 1):
            try:
                resp = requests.get(
                    url,
                    params=params,
                    headers=_headers,
                    timeout=self._timeout,
                )
                if resp.status_code == 200:
                    return resp
                if resp.status_code in (400, 404):
                    logger.warning("%s: HTTP %d — %s", name, resp.status_code, url)
                    return None
                if resp.status_code < 500:
                    logger.warning("%s: HTTP %d — %s", name, resp.status_code, url)
                    return None
                logger.warning(
                    "%s: HTTP %d on attempt %d/%d",
                    name,
                    resp.status_code,
                    attempt + 1,
                    self._retry + 1,
                )
            except Exception as exc:
                logger.warning(
                    "%s: request error on attempt %d/%d — %s",
                    name,
                    attempt + 1,
                    self._retry + 1,
                    exc,
                )
            if attempt < self._retry:
                time.sleep(2**attempt)
        return None


# ============================================================================
# BisFetcher — aggregate datasource fetcher
# ============================================================================


class BisFetcher(BaseFetcher):
    """Fetch and merge all configured BIS concepts.

    ``AnnualFetcher`` and ``QuarterlyFetcher`` see BIS as one datasource. The detail of
    routing concepts to WS_CBPOL, WS_CREDIT_GAP, WS_DSR, WS_SPP, or WS_EER
    stays inside this class and is driven by ``config_bis``.
    """

    def __init__(self, timeout: int = 120, retry: int = 2) -> None:
        self._sub_fetchers: Dict[str, BaseFetcher] = {}
        for fetcher in (
            BisPolicyRateFetcher(timeout=timeout, retry=retry),
            BisCreditFetcher(timeout=timeout, retry=retry),
            BisDebtServiceFetcher(timeout=timeout, retry=retry),
            BisPropertyPriceFetcher(timeout=timeout, retry=retry),
            BisEerFetcher(timeout=timeout, retry=retry),
        ):
            self._sub_fetchers[fetcher.source_name] = fetcher
        logger.info(
            "BisFetcher initialised with sources=%s.", sorted(self._sub_fetchers)
        )

    @property
    def source_name(self) -> str:
        return "BIS"

    @property
    def source_config(self):
        return BIS_SOURCE_CONFIG

    @property
    def sub_fetchers(self) -> Dict[str, BaseFetcher]:
        """BIS dataset fetchers keyed by their source names."""
        return dict(self._sub_fetchers)

    def fetch(
        self,
        concepts: Optional[List[str]] = None,
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch all requested BIS concepts and return one tidy wide frame."""
        requested = list(concepts or BIS_CONCEPTS)
        frames: List[pd.DataFrame] = []

        for concept in requested:
            source = BIS_CONCEPT_ROUTER.get(concept)
            if source is None:
                logger.warning("BisFetcher: unsupported concept '%s'.", concept)
                continue
            fetcher = self._sub_fetchers.get(source)
            if fetcher is None:
                logger.warning(
                    "BisFetcher: no fetcher registered for source '%s'.", source
                )
                continue

            df = fetcher.fetch(
                concepts=[concept],
                ref_areas=ref_areas,
                start_period=start_period,
                end_period=end_period,
                frequency=frequency,
            )
            if not df.empty:
                frames.append(df)

        if not frames:
            logger.warning("BisFetcher: no data retrieved for concepts=%s.", requested)
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD"] + requested)

        result = frames[0]
        for df in frames[1:]:
            result = result.merge(df, on=["REF_AREA", "TIME_PERIOD"], how="outer")

        result = result.sort_values(["REF_AREA", "TIME_PERIOD"]).reset_index(drop=True)
        self.validate_output(result, frequency=frequency or "A")
        logger.info(
            "BisFetcher: %d rows, %d countries, concepts=%s.",
            len(result),
            result["REF_AREA"].nunique(),
            sorted(c for c in result.columns if c not in {"REF_AREA", "TIME_PERIOD"}),
        )
        return result


# ============================================================================
# BisPolicyRateFetcher — BIS WS_CBPOL (central bank policy rates)
# ============================================================================

_EURO_AREA_MEMBERS: set = set(POLICY_RATE_EURO_AREA_MEMBERS)


class BisPolicyRateFetcher(_BisHttpMixin, BaseFetcher):
    """Fetch central bank policy rates from BIS WS_CBPOL flow version 1.0.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.  Default 60.
    retry:
        Number of retries on transient HTTP errors.  Default 2.
    """

    def __init__(self, timeout: int = 60, retry: int = 2) -> None:
        self._timeout = timeout
        self._retry = retry
        logger.info("BisPolicyRateFetcher initialised (BIS WS_CBPOL).")

    @property
    def source_name(self) -> str:
        return "BIS_POLICY_RATE"

    def fetch(
        self,
        concepts: List[str],
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch annual central bank policy rate data from BIS WS_CBPOL."""
        areas = [a.upper() for a in (ref_areas or list(POLICY_RATE_SUPPORTED_AREAS))]
        valid = [a for a in areas if a in POLICY_RATE_SUPPORTED_AREAS]
        skipped = [a for a in areas if a not in POLICY_RATE_SUPPORTED_AREAS]
        if skipped:
            logger.info(
                "BisPolicyRateFetcher: unsupported areas (skipped): %s", skipped
            )
        if not valid:
            logger.warning("BisPolicyRateFetcher: no valid country codes.")
            return pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD", POLICY_RATE_CONCEPT]
            )

        output_frequency = (frequency or "A").upper()
        if output_frequency not in {"A", "Q"}:
            raise ValueError("BIS policy rates support annual or quarterly output.")
        df = self._fetch_bis(valid, start_period, end_period, output_frequency)
        if df.empty:
            logger.warning(
                "BisPolicyRateFetcher: no data retrieved for areas=%s.", valid
            )
            return pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD", POLICY_RATE_CONCEPT]
            )

        self.validate_output(df, frequency=output_frequency)
        logger.info(
            "BisPolicyRateFetcher: fetched %d rows for %d countries.",
            len(df),
            df["REF_AREA"].nunique(),
        )
        return df

    # ------------------------------------------------------------------
    # BIS SDMX fetch
    # ------------------------------------------------------------------

    def _fetch_bis(
        self,
        iso2_areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
        frequency: str = "A",
    ) -> pd.DataFrame:
        """Fetch BIS WS_CBPOL in batches and aggregate to annual.

        Euro area countries (DE, FR, IT, ...) only have national central bank
        rate data up to their euro-area accession year.  Post-accession data
        is under code XM (ECB rate).  This method transparently fetches XM
        when any euro area member is requested, and backfills the individual
        country series from XM for years where their own data is missing.
        """
        euro_requested = [a for a in iso2_areas if a in _EURO_AREA_MEMBERS]
        fetch_areas = list(iso2_areas)
        if euro_requested and "XM" not in fetch_areas:
            fetch_areas = fetch_areas + ["XM"]

        all_monthly: Dict[str, Dict[str, float]] = {}
        for i in range(0, len(fetch_areas), BIS_BATCH_SIZE):
            batch = fetch_areas[i : i + BIS_BATCH_SIZE]
            area_key = "+".join(batch)
            key = f"M.{area_key}"
            url = _data_query_url(POLICY_RATE_FLOW, key)
            params = _time_period_params(
                start_period,
                end_period,
                start_suffix="-01",
                end_suffix="-12",
            )

            logger.debug(
                "BIS WS_CBPOL batch %d/%d: %s",
                i // BIS_BATCH_SIZE + 1,
                -(-len(fetch_areas) // BIS_BATCH_SIZE),
                url,
            )
            resp = self._get_with_retry(url, params)
            if resp is None:
                continue
            try:
                payload = resp.json()
            except Exception as exc:
                logger.error("BIS WS_CBPOL: non-JSON response: %s", exc)
                continue
            batch_monthly = _parse_bis_sdmx_to_periods(
                payload,
                area_dim_ids=("REF_AREA", "AREA"),
                log_label="BIS WS_CBPOL",
            )
            for iso2, ym_vals in batch_monthly.items():
                all_monthly.setdefault(iso2, {}).update(ym_vals)

        # Backfill euro area members from XM for months with no own data
        if euro_requested and "XM" in all_monthly:
            xm_data = all_monthly["XM"]
            for country in euro_requested:
                existing = all_monthly.get(country, {})
                filled = {ym: val for ym, val in xm_data.items() if ym not in existing}
                if filled:
                    all_monthly.setdefault(country, {}).update(filled)

        # Drop XM if the caller did not explicitly request it
        if "XM" not in iso2_areas:
            all_monthly.pop("XM", None)

        if frequency == "Q":
            return _aggregate_monthly_to_quarterly(
                all_monthly, POLICY_RATE_CONCEPT, method="last", rounding=4
            )
        return self._monthly_to_annual_rate(all_monthly)

    # ------------------------------------------------------------------
    # Annual aggregation — December-preferred collapse of monthly data
    # ------------------------------------------------------------------

    def _monthly_to_annual_rate(
        self, monthly: Dict[str, Dict[str, float]]
    ) -> pd.DataFrame:
        """Convert monthly policy rates to annual (December or Q4 mean)."""
        rows = []
        for iso2, ym_vals in monthly.items():
            by_year: Dict[int, Dict[int, float]] = {}
            for ym, val in ym_vals.items():
                try:
                    year = int(ym[:4])
                    month = int(ym[5:7]) if len(ym) >= 7 else 12
                except (ValueError, IndexError):
                    continue
                by_year.setdefault(year, {})[month] = val

            for year, mv in by_year.items():
                if 12 in mv:
                    annual_val = mv[12]
                else:
                    q4 = [v for m, v in mv.items() if m in (10, 11, 12)]
                    vals = q4 if q4 else list(mv.values())
                    annual_val = sum(vals) / len(vals)
                rows.append(
                    {
                        "REF_AREA": iso2,
                        "TIME_PERIOD": year,
                        POLICY_RATE_CONCEPT: round(annual_val, 4),
                    }
                )

        if not rows:
            return pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD", POLICY_RATE_CONCEPT]
            )
        return (
            pd.DataFrame(rows)
            .sort_values(["REF_AREA", "TIME_PERIOD"])
            .reset_index(drop=True)
        )


# ============================================================================
# BisCreditFetcher — BIS WS_CREDIT_GAP (credit-to-GDP ratio and Basel III gap)
# ============================================================================


class BisCreditFetcher(_BisHttpMixin, BaseFetcher):
    """Fetch total credit-to-GDP ratio from BIS WS_CREDIT_GAP dataset.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.  Default 120 (BIS can be slow).
    retry:
        Number of retries on transient HTTP errors.  Default 2.
    """

    def __init__(self, timeout: int = 120, retry: int = 2) -> None:
        self._timeout = timeout
        self._retry = retry
        logger.info("BisCreditFetcher initialised.")

    # ------------------------------------------------------------------
    # BaseFetcher interface
    # ------------------------------------------------------------------

    @property
    def source_name(self) -> str:
        return "BIS_CREDIT"

    def fetch(
        self,
        concepts: List[str],
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch annual credit data from BIS WS_CREDIT_GAP.

        Parameters
        ----------
        concepts:
            ``["CREDIT_TO_GDP"]`` (actual ratio, CG_DTYPE=A) or
            ``["CREDIT_GAP"]`` (Basel III gap, CG_DTYPE=C).
        ref_areas:
            ISO-2 country codes.  Defaults to all supported BIS countries.
        start_period:
            First year as a string (e.g. ``"1990"``).
        end_period:
            Last year.

        Returns
        -------
        pd.DataFrame
            Tidy frame with columns ``REF_AREA``, ``TIME_PERIOD``, and
            the requested concept column.
        """
        # Determine which concept we are fetching
        want_gap = "CREDIT_GAP" in (concepts or [])
        concept_out = CREDIT_GAP_CONCEPT if want_gap else CREDIT_CONCEPT
        key_tpl = CREDIT_GAP_KEY_TEMPLATE if want_gap else CREDIT_KEY_TEMPLATE

        areas = [a.upper() for a in (ref_areas or list(CREDIT_SUPPORTED_AREAS))]
        valid = [a for a in areas if a in CREDIT_SUPPORTED_AREAS]
        skipped = [a for a in areas if a not in CREDIT_SUPPORTED_AREAS]
        if skipped:
            logger.info("BisCreditFetcher: unsupported areas (skipped): %s", skipped)
        if not valid:
            logger.warning("BisCreditFetcher: no valid country codes.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])

        output_frequency = (frequency or "A").upper()
        if output_frequency not in {"A", "Q"}:
            raise ValueError("BIS credit supports annual or quarterly output.")
        df = self._fetch_bis(
            valid, start_period, end_period, key_tpl, concept_out, output_frequency
        )
        if df.empty:
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])

        self.validate_output(df, frequency=output_frequency)
        logger.info(
            "BisCreditFetcher (%s): fetched %d rows for %d countries.",
            concept_out,
            len(df),
            df["REF_AREA"].nunique(),
        )
        return df

    # ------------------------------------------------------------------
    # BIS SDMX fetch
    # ------------------------------------------------------------------

    def _fetch_bis(
        self,
        iso2_areas: List[str],
        start_period: Optional[str],
        end_period: Optional[str],
        key_template: str = CREDIT_KEY_TEMPLATE,
        concept_out: str = CREDIT_CONCEPT,
        frequency: str = "A",
    ) -> pd.DataFrame:
        """Fetch BIS WS_CREDIT_GAP in batches to avoid HTTP 406 (too many areas)."""
        all_quarterly: Dict[str, Dict[str, float]] = {}
        for i in range(0, len(iso2_areas), BIS_BATCH_SIZE):
            batch = iso2_areas[i : i + BIS_BATCH_SIZE]
            area_key = "+".join(batch)
            key = key_template.format(areas=area_key)
            url = _data_query_url(CREDIT_FLOW, key)
            params = _time_period_params(
                start_period,
                end_period,
                start_suffix="-Q1",
                end_suffix="-Q4",
            )

            logger.debug(
                "BIS credit batch %d/%d: %s",
                i // BIS_BATCH_SIZE + 1,
                -(-len(iso2_areas) // BIS_BATCH_SIZE),
                url,
            )
            resp = self._get_with_retry(url, params)
            if resp is None:
                continue
            try:
                payload = resp.json()
            except Exception as exc:
                logger.error("BIS credit: non-JSON response: %s", exc)
                continue
            batch_quarterly = _parse_bis_sdmx_to_periods(
                payload,
                area_dim_ids=("BORROWERS_CTY", "REF_AREA"),
                log_label="BIS credit",
            )
            for iso2, qvals in batch_quarterly.items():
                all_quarterly.setdefault(iso2, {}).update(qvals)

        if frequency == "Q":
            return _period_dict_to_frame(all_quarterly, concept_out, "Q")
        return _aggregate_quarterly_to_annual(all_quarterly, concept_out)


# ============================================================================
# Shared SDMX JSON parser utility
# ============================================================================


def _parse_bis_sdmx_to_periods(
    payload: dict,
    area_dim_ids: tuple = ("BORROWERS_CTY", "REF_AREA"),
    log_label: str = "BIS",
) -> Dict[str, Dict[str, float]]:
    """Parse a BIS SDMX-JSON response into a (iso2 -> {period_str: value}) dict.

    Works for both quarterly (e.g. "2024-Q4") and monthly (e.g. "2024-01")
    time values.  The country dimension is located by searching for any of
    *area_dim_ids* in the series dimensions.  Falls back to position 1 (or 0
    for single-dimension datasets).

    Parameters
    ----------
    payload:
        Parsed JSON response body from the BIS SDMX API.
    area_dim_ids:
        Dimension IDs to search for to locate the country dimension.
        BIS uses ``BORROWERS_CTY`` (DSR, credit) or ``REF_AREA`` (SPP, EER).
    log_label:
        Short label for log messages.

    Returns
    -------
    dict
        ``{iso2: {period_str: float}}``
    """
    data_node = payload.get("data", payload)
    datasets = data_node.get("dataSets", [])
    _raw_struct = data_node.get("structures") or data_node.get("structure")
    if isinstance(_raw_struct, list):
        structures = _raw_struct
    elif isinstance(_raw_struct, dict):
        structures = [_raw_struct]
    else:
        structures = []

    if not datasets or not structures:
        logger.warning("%s: empty response (no dataSets or structure).", log_label)
        return {}

    struct = structures[0]
    if not isinstance(struct, dict):
        return {}

    dims = struct.get("dimensions", {})
    series_dims = dims.get("series", [])
    obs_dims = dims.get("observation", [])
    dim_ids = [d.get("id", "") for d in series_dims]

    # Locate the country/area dimension
    area_pos: Optional[int] = None
    for i, did in enumerate(dim_ids):
        if any(aid in did for aid in area_dim_ids):
            area_pos = i
            break
    if area_pos is None:
        area_pos = 1 if len(series_dims) > 1 else 0

    area_values = (
        series_dims[area_pos].get("values", []) if area_pos < len(series_dims) else []
    )
    time_values = obs_dims[0].get("values", []) if obs_dims else []

    result: Dict[str, Dict[str, float]] = {}
    for key_str, series_data in datasets[0].get("series", {}).items():
        parts = key_str.split(":")
        try:
            a_idx = int(parts[area_pos])
        except (IndexError, ValueError):
            continue
        if a_idx >= len(area_values):
            continue
        iso2 = area_values[a_idx].get("id", str(a_idx))

        for t_str, obs_list in series_data.get("observations", {}).items():
            try:
                t_idx = int(t_str)
                period = time_values[t_idx].get(
                    "id", time_values[t_idx].get("value", "")
                )
                val = (
                    float(obs_list[0])
                    if obs_list and obs_list[0] is not None
                    else float("nan")
                )
            except (IndexError, ValueError, TypeError, KeyError):
                continue
            if not pd.isna(val):
                result.setdefault(iso2, {})[period] = val

    return result


def _aggregate_quarterly_to_annual(
    quarterly: Dict[str, Dict[str, float]],
    concept_out: str,
    rounding: int = 2,
) -> pd.DataFrame:
    """Aggregate quarterly (iso2 -> {Qstr: val}) to annual, Q4-preferred."""
    rows = []
    for iso2, qvals in quarterly.items():
        by_year: Dict[int, Dict[int, float]] = {}
        for qstr, val in qvals.items():
            try:
                if "-Q" in qstr:
                    year, q = int(qstr[:4]), int(qstr[-1])
                elif len(qstr) == 6 and qstr[4] == "Q":
                    year, q = int(qstr[:4]), int(qstr[5])
                else:
                    year, q = int(qstr[:4]), 4
            except (ValueError, IndexError):
                continue
            by_year.setdefault(year, {})[q] = val

        for year, qdict in by_year.items():
            annual_val = qdict[4] if 4 in qdict else sum(qdict.values()) / len(qdict)
            rows.append(
                {
                    "REF_AREA": iso2,
                    "TIME_PERIOD": year,
                    concept_out: round(annual_val, rounding),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])
    return (
        pd.DataFrame(rows)
        .sort_values(["REF_AREA", "TIME_PERIOD"])
        .reset_index(drop=True)
    )


def _aggregate_monthly_to_annual(
    monthly: Dict[str, Dict[str, float]],
    concept_out: str,
    rounding: int = 2,
) -> pd.DataFrame:
    """Aggregate monthly (iso2 -> {YYYY-MM: val}) to annual mean."""
    rows = []
    for iso2, mvals in monthly.items():
        by_year: Dict[int, list] = {}
        for mstr, val in mvals.items():
            try:
                year = int(mstr[:4])
            except (ValueError, IndexError):
                continue
            by_year.setdefault(year, []).append(val)

        for year, vals in by_year.items():
            rows.append(
                {
                    "REF_AREA": iso2,
                    "TIME_PERIOD": year,
                    concept_out: round(sum(vals) / len(vals), rounding),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])
    return (
        pd.DataFrame(rows)
        .sort_values(["REF_AREA", "TIME_PERIOD"])
        .reset_index(drop=True)
    )


def _period_dict_to_frame(
    observations: Dict[str, Dict[str, float]],
    concept_out: str,
    frequency: str,
    rounding: int = 2,
) -> pd.DataFrame:
    """Convert parsed BIS period dictionaries to a canonical native frame."""
    from macropy.data.core.periods import normalise_period

    rows = []
    for area, values in observations.items():
        for period, value in values.items():
            try:
                parsed = normalise_period(period, frequency)
            except ValueError:
                continue
            rows.append(
                {
                    "REF_AREA": area,
                    "TIME_PERIOD": parsed,
                    concept_out: round(value, rounding),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])
    return (
        pd.DataFrame(rows)
        .sort_values(["REF_AREA", "TIME_PERIOD"])
        .reset_index(drop=True)
    )


def _aggregate_monthly_to_quarterly(
    monthly: Dict[str, Dict[str, float]],
    concept_out: str,
    method: str = "mean",
    rounding: int = 2,
) -> pd.DataFrame:
    """Aggregate parsed monthly observations to quarterly mean or last value."""
    grouped: Dict[str, Dict[str, list[tuple[int, float]]]] = {}
    for area, values in monthly.items():
        for period, value in values.items():
            try:
                year, month = int(period[:4]), int(period[5:7])
            except (ValueError, IndexError):
                continue
            quarter_number = (month - 1) // 3 + 1
            grouped.setdefault(area, {}).setdefault(
                f"{year}Q{quarter_number}", []
            ).append((month, value))
    collapsed: Dict[str, Dict[str, float]] = {}
    for area, quarters in grouped.items():
        for quarter_code, monthly_values in quarters.items():
            value = (
                max(monthly_values)[1]
                if method == "last"
                else sum(v for _, v in monthly_values) / len(monthly_values)
            )
            collapsed.setdefault(area, {})[quarter_code] = value
    return _period_dict_to_frame(collapsed, concept_out, "Q", rounding)


# ============================================================================
# BisDebtServiceFetcher — BIS WS_DSR (Debt Service Ratios)
# ============================================================================


class BisDebtServiceFetcher(_BisHttpMixin, BaseFetcher):
    """Fetch private sector debt service ratios from BIS WS_DSR.

    The debt service ratio (DSR) measures the fraction of income devoted
    to principal and interest repayments.  It is the BIS's primary early-
    warning indicator for banking crises: DSR compression consistently
    leads financial stress by 2–3 years.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.  Default 120.
    retry:
        Number of retries on transient HTTP errors.  Default 2.
    """

    def __init__(self, timeout: int = 120, retry: int = 2) -> None:
        self._timeout = timeout
        self._retry = retry
        logger.info("BisDebtServiceFetcher initialised (BIS WS_DSR).")

    @property
    def source_name(self) -> str:
        return "BIS_DSR"

    def fetch(
        self,
        concepts: List[str],
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch annual private sector debt service ratio (% of income)."""
        areas = [a.upper() for a in (ref_areas or list(DSR_SUPPORTED_AREAS))]
        valid = [a for a in areas if a in DSR_SUPPORTED_AREAS]
        skipped = [a for a in areas if a not in DSR_SUPPORTED_AREAS]
        if skipped:
            logger.info(
                "BisDebtServiceFetcher: unsupported areas (skipped): %s", skipped
            )
        if not valid:
            logger.warning("BisDebtServiceFetcher: no valid country codes.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", DSR_CONCEPT])

        concept_out = next(
            (concept for concept in concepts if concept in DSR_CONCEPT_BORROWER),
            DSR_CONCEPT,
        )
        borrower = DSR_CONCEPT_BORROWER[concept_out]
        all_quarterly: Dict[str, Dict[str, float]] = {}
        for i in range(0, len(valid), BIS_BATCH_SIZE):
            batch = valid[i : i + BIS_BATCH_SIZE]
            key = (
                DSR_KEY_TEMPLATE.format(areas="+".join(batch)).rsplit(".", 1)[0]
                + f".{borrower}"
            )
            url = _data_query_url(DSR_FLOW, key)
            params = _time_period_params(
                start_period,
                end_period,
                start_suffix="-Q1",
                end_suffix="-Q4",
            )

            logger.debug(
                "BIS DSR batch %d/%d: %s",
                i // BIS_BATCH_SIZE + 1,
                -(-len(valid) // BIS_BATCH_SIZE),
                url,
            )
            resp = self._get_with_retry(url, params)
            if resp is None:
                continue
            try:
                payload = resp.json()
            except Exception as exc:
                logger.error("BIS DSR: non-JSON response: %s", exc)
                continue
            batch_q = _parse_bis_sdmx_to_periods(payload, log_label="BIS DSR")
            for iso2, qvals in batch_q.items():
                all_quarterly.setdefault(iso2, {}).update(qvals)

        output_frequency = (frequency or "A").upper()
        if output_frequency not in {"A", "Q"}:
            raise ValueError("BIS debt service supports annual or quarterly output.")
        df = (
            _period_dict_to_frame(all_quarterly, concept_out, "Q")
            if output_frequency == "Q"
            else _aggregate_quarterly_to_annual(all_quarterly, concept_out)
        )
        if df.empty:
            logger.warning("BisDebtServiceFetcher: no data retrieved.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])

        self.validate_output(df, frequency=output_frequency)
        logger.info(
            "BisDebtServiceFetcher: %d rows, %d countries.",
            len(df),
            df["REF_AREA"].nunique(),
        )
        return df


# ============================================================================
# BisPropertyPriceFetcher — BIS WS_SPP (Residential Property Prices)
# ============================================================================


class BisPropertyPriceFetcher(_BisHttpMixin, BaseFetcher):
    """Fetch real residential property prices from BIS WS_SPP.

    Returns the CPI-deflated residential property price index (base 2010=100).
    House-price cycles are closely aligned with the credit cycle and are a
    leading indicator of banking sector stress in the BIS early-warning
    indicator literature.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.  Default 120.
    retry:
        Number of retries on transient HTTP errors.  Default 2.
    """

    def __init__(self, timeout: int = 120, retry: int = 2) -> None:
        self._timeout = timeout
        self._retry = retry
        logger.info("BisPropertyPriceFetcher initialised (BIS WS_SPP).")

    @property
    def source_name(self) -> str:
        return "BIS_SPP"

    def fetch(
        self,
        concepts: List[str],
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch annual real residential property price index (2010=100)."""
        areas = [a.upper() for a in (ref_areas or list(SPP_SUPPORTED_AREAS))]
        valid = [a for a in areas if a in SPP_SUPPORTED_AREAS]
        skipped = [a for a in areas if a not in SPP_SUPPORTED_AREAS]
        if skipped:
            logger.info(
                "BisPropertyPriceFetcher: unsupported areas (skipped): %s", skipped
            )
        if not valid:
            logger.warning("BisPropertyPriceFetcher: no valid country codes.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", SPP_CONCEPT])

        concept_out = next(
            (concept for concept in concepts if concept in SPP_CONCEPT_VALUE),
            SPP_CONCEPT,
        )
        value_type = SPP_CONCEPT_VALUE[concept_out]
        concept_out = next(
            (concept for concept in concepts if concept in DSR_CONCEPT_BORROWER),
            DSR_CONCEPT,
        )
        DSR_CONCEPT_BORROWER[concept_out]
        all_quarterly: Dict[str, Dict[str, float]] = {}
        for i in range(0, len(valid), BIS_BATCH_SIZE):
            batch = valid[i : i + BIS_BATCH_SIZE]
            key = SPP_KEY_TEMPLATE.format(areas="+".join(batch)).replace(
                ".R.628", f".{value_type}.628"
            )
            url = _data_query_url(SPP_FLOW, key)
            params = _time_period_params(
                start_period,
                end_period,
                start_suffix="-Q1",
                end_suffix="-Q4",
            )

            logger.debug(
                "BIS SPP batch %d/%d: %s",
                i // BIS_BATCH_SIZE + 1,
                -(-len(valid) // BIS_BATCH_SIZE),
                url,
            )
            resp = self._get_with_retry(url, params)
            if resp is None:
                continue
            try:
                payload = resp.json()
            except Exception as exc:
                logger.error("BIS SPP: non-JSON response: %s", exc)
                continue
            batch_q = _parse_bis_sdmx_to_periods(payload, log_label="BIS SPP")
            for iso2, qvals in batch_q.items():
                # Each (iso2, quarter) may have multiple UNIT_MEASURE series;
                # _parse_bis_sdmx_to_periods de-duplicates by keeping the last
                # value seen for each period — they differ only in base year, so
                # we always want only one (628 = 2010-base index was in the key).
                all_quarterly.setdefault(iso2, {}).update(qvals)

        output_frequency = (frequency or "A").upper()
        if output_frequency not in {"A", "Q"}:
            raise ValueError("BIS property prices support annual or quarterly output.")
        df = (
            _period_dict_to_frame(all_quarterly, concept_out, "Q")
            if output_frequency == "Q"
            else _aggregate_quarterly_to_annual(all_quarterly, concept_out)
        )
        if df.empty:
            logger.warning("BisPropertyPriceFetcher: no data retrieved.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", concept_out])

        self.validate_output(df, frequency=output_frequency)
        logger.info(
            "BisPropertyPriceFetcher: %d rows, %d countries.",
            len(df),
            df["REF_AREA"].nunique(),
        )
        return df


# ============================================================================
# BisEerFetcher — BIS WS_EER (Real Effective Exchange Rates)
# ============================================================================


class BisEerFetcher(_BisHttpMixin, BaseFetcher):
    """Fetch real effective exchange rates from BIS WS_EER.

    Returns the CPI-deflated broad-basket REER index (base 2020=100),
    aggregated to annual means from monthly values.  REER misalignment is a
    leading indicator of currency crises and external-sector stress; it
    complements the IMF PPP conversion rate for competitiveness analysis.

    Note: REF_AREA is the *last* (4th) dimension in WS_EER, unlike the other
    BIS datasets where it is the 2nd dimension.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.  Default 120.
    retry:
        Number of retries on transient HTTP errors.  Default 2.
    """

    def __init__(self, timeout: int = 120, retry: int = 2) -> None:
        self._timeout = timeout
        self._retry = retry
        logger.info("BisEerFetcher initialised (BIS WS_EER).")

    @property
    def source_name(self) -> str:
        return "BIS_EER"

    def fetch(
        self,
        concepts: List[str],
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
        *,
        frequency: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch annual REER (mean of monthly values, index 2020=100)."""
        areas = [a.upper() for a in (ref_areas or list(EER_SUPPORTED_AREAS))]
        valid = [a for a in areas if a in EER_SUPPORTED_AREAS]
        skipped = [a for a in areas if a not in EER_SUPPORTED_AREAS]
        if skipped:
            logger.info("BisEerFetcher: unsupported areas (skipped): %s", skipped)
        if not valid:
            logger.warning("BisEerFetcher: no valid country codes.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", EER_CONCEPT])

        concept_out = next(
            (concept for concept in concepts if concept in EER_CONCEPT_TYPE),
            EER_CONCEPT,
        )
        eer_type = EER_CONCEPT_TYPE[concept_out]
        all_monthly: Dict[str, Dict[str, float]] = {}
        for i in range(0, len(valid), BIS_BATCH_SIZE):
            batch = valid[i : i + BIS_BATCH_SIZE]
            key = EER_KEY_TEMPLATE.replace(".R.", f".{eer_type}.").format(
                areas="+".join(batch)
            )
            url = _data_query_url(EER_FLOW, key)
            params = _time_period_params(
                start_period,
                end_period,
                start_suffix="-01",
                end_suffix="-12",
            )

            logger.debug(
                "BIS EER batch %d/%d: %s",
                i // BIS_BATCH_SIZE + 1,
                -(-len(valid) // BIS_BATCH_SIZE),
                url,
            )
            resp = self._get_with_retry(url, params)
            if resp is None:
                continue
            try:
                payload = resp.json()
            except Exception as exc:
                logger.error("BIS EER: non-JSON response: %s", exc)
                continue
            # REF_AREA is the last (3rd-index) dimension in WS_EER —
            # _parse_bis_sdmx_to_periods finds it by searching for "REF_AREA"
            batch_m = _parse_bis_sdmx_to_periods(payload, log_label="BIS EER")
            for iso2, mvals in batch_m.items():
                all_monthly.setdefault(iso2, {}).update(mvals)

        output_frequency = (frequency or "A").upper()
        if output_frequency not in {"A", "Q"}:
            raise ValueError("BIS EER supports annual or quarterly output.")
        df = (
            _aggregate_monthly_to_quarterly(all_monthly, concept_out)
            if output_frequency == "Q"
            else _aggregate_monthly_to_annual(all_monthly, concept_out)
        )
        if df.empty:
            logger.warning("BisEerFetcher: no data retrieved.")
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", EER_CONCEPT])

        self.validate_output(df, frequency=output_frequency)
        logger.info(
            "BisEerFetcher: %d rows, %d countries.", len(df), df["REF_AREA"].nunique()
        )
        return df
