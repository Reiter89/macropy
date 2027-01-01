"""Explicit provider update orchestration for the MacroPy Data tab."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Callable, Mapping, Sequence, TypedDict

import pandas as pd

from macropy.config.data.config_group_helpers import resolve_areas
from macropy.config.data.config_metadata import IndicatorSpec
from macropy.data.catalog import series_for, source_name
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.fetchers.bis.fetcher_bis import BisFetcher
from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_annual import OecdAnnualFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher
from macropy.data.mapping import mapper_for
from macropy.data.orchestration.update_ranges import plan_provider_update_ranges
from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache

__all__ = ["ProviderUpdateResult", "update_provider", "update_all_providers"]

PROVIDERS = ("imf", "bis", "oecd")
PAUSED_PROVIDERS = {
    "bis": "BIS updates are paused while the source is unavailable.",
}


class _ProviderRequestArgs(TypedDict):
    source_name: str
    ref_areas: list[str]
    concepts: list[str]
    start_period: str
    end_period: str | None
    frequency: str


@dataclass(frozen=True)
class ProviderUpdateResult:
    provider: str
    frequency: str
    state: str
    rows: int = 0
    cache_hit: bool = False
    message: str = ""
    requested_concepts: tuple[str, ...] = ()
    returned_concepts: tuple[str, ...] = ()
    missing_concepts: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ProviderFetch:
    """One provider call together with its fetcher's query diagnostics."""

    callback: Callable[[], pd.DataFrame]
    fetcher: BaseFetcher

    def __call__(self) -> pd.DataFrame:
        return self.callback()

    def set_progress_callback(self, progress_callback: Callable[[str], None]) -> None:
        """Attach progress reporting to fetchers that support it."""
        setter = getattr(self.fetcher, "set_progress_callback", None)
        if callable(setter):
            setter(progress_callback)

    @property
    def query_provenance(self) -> list[Mapping[str, object]]:
        return list(getattr(self.fetcher, "query_provenance", []))

    @property
    def query_errors(self) -> list[Mapping[str, object]]:
        return list(getattr(self.fetcher, "query_errors", []))


def update_provider(
    provider: str,
    annual_request: AnnualDataRequest,
    quarterly_request: QuarterlyDataRequest,
    cache: ProviderPanelCache,
    series: ProviderIndicatorStore,
    *,
    force_refresh: bool = False,
    progress_callback: Callable[[str], None] | None = None,
    frequencies: Sequence[str] = ("A", "Q"),
) -> list[ProviderUpdateResult]:
    """Update one provider's configured annual and quarterly indicator layers."""
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider}")
    selected_frequencies = tuple(dict.fromkeys(value.upper() for value in frequencies))
    invalid_frequencies = set(selected_frequencies).difference({"A", "Q"})
    if invalid_frequencies:
        raise ValueError(f"Unsupported frequencies: {sorted(invalid_frequencies)}")
    if provider in PAUSED_PROVIDERS:
        return [
            ProviderUpdateResult(
                provider,
                frequency,
                "skipped",
                message=PAUSED_PROVIDERS[provider],
            )
            for frequency in selected_frequencies
        ]
    results = []
    for frequency in selected_frequencies:
        request = annual_request if frequency == "A" else quarterly_request
        try:
            if progress_callback is not None:
                progress_callback(f"{provider.upper()} · planning {frequency} update")
            source_name, areas, concepts, start, end, _fetch = _provider_request(
                provider, frequency, request
            )
            observations = series.observation_periods(
                source_name, frequency, concepts, areas
            )
            checked_intervals = cache.coverage_checks(
                source_name, frequency, concepts, areas
            )
            # A database may already contain observations while having no
            # coverage ledger for the current request version. Recheck that
            # selected window as one coalesced plan and bypass old response
            # cache entries so updated provider requests are exercised once.
            coverage_complete = (
                bool(concepts)
                and bool(areas)
                and all(
                    (concept, area) in checked_intervals
                    for concept in concepts
                    for area in areas
                )
            )
            planning_observations = observations if coverage_complete else {}
            planned_ranges = plan_provider_update_ranges(
                frequency=frequency,
                start_period=start,
                end_period=end,
                concepts=concepts,
                areas=areas,
                observations=planning_observations,
                checked_intervals=checked_intervals,
            )
            if not planned_ranges:
                results.append(
                    ProviderUpdateResult(
                        provider=provider,
                        frequency=frequency,
                        state="up_to_date",
                        message="Stored history has no unchecked gaps or due refresh window.",
                        requested_concepts=tuple(concepts),
                    )
                )
                continue
            results.append(
                _update_provider_ranges(
                    provider,
                    frequency,
                    request,
                    planned_ranges,
                    cache,
                    series,
                    concepts,
                    force_refresh=force_refresh or not coverage_complete,
                    progress_callback=progress_callback,
                )
            )
        except Exception as error:
            results.append(
                ProviderUpdateResult(provider, frequency, "failed", message=str(error))
            )
    return results


def update_all_providers(
    annual_request: AnnualDataRequest,
    quarterly_request: QuarterlyDataRequest,
    cache: ProviderPanelCache,
    series: ProviderIndicatorStore,
    *,
    force_refresh: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, list[ProviderUpdateResult]]:
    """Update all providers independently, preserving successful results."""
    results = {}
    for provider in PROVIDERS:
        if progress_callback is not None:
            results[provider] = update_provider(
                provider,
                annual_request,
                quarterly_request,
                cache,
                series,
                force_refresh=force_refresh,
                progress_callback=progress_callback,
            )
        else:
            results[provider] = update_provider(
                provider,
                annual_request,
                quarterly_request,
                cache,
                series,
                force_refresh=force_refresh,
            )
    return results


def _update_provider_ranges(
    provider: str,
    frequency: str,
    request: AnnualDataRequest | QuarterlyDataRequest,
    planned_ranges,
    cache: ProviderPanelCache,
    series: ProviderIndicatorStore,
    requested_concepts: list[str],
    *,
    force_refresh: bool,
    progress_callback: Callable[[str], None] | None,
) -> ProviderUpdateResult:
    """Fetch and persist each planned gap or revision interval."""
    total_rows = 0
    returned: set[str] = set()
    errors: list[str] = []
    cache_hits = []
    for planned in planned_ranges:
        scoped_request = _scoped_request(
            provider,
            frequency,
            request,
            areas=list(planned.areas),
            concepts=list(planned.concepts),
            start=planned.start_period,
            end=planned.end_period,
        )
        source_name, areas, concepts, start, end, fetch = _provider_request(
            provider, frequency, scoped_request
        )
        if progress_callback is not None:
            range_suffix = f"{start}–{end or 'latest'} · {len(areas)} area(s)"

            def report_progress(
                message: str,
                callback: Callable[[str], None] = progress_callback,
                suffix: str = range_suffix,
            ) -> None:
                callback(f"{message} · {suffix}")

            fetch.set_progress_callback(report_progress)
        args: _ProviderRequestArgs = {
            "source_name": source_name,
            "ref_areas": areas,
            "concepts": concepts,
            "start_period": start,
            "end_period": end,
            "frequency": frequency,
        }
        provenance: Sequence[Mapping[str, object]]
        query_errors: list[Mapping[str, object]]
        frequency_label = "Annual" if frequency == "A" else "Quarterly"
        range_label = (
            f"{provider.upper()} · {frequency_label} · {start}–{end or 'latest'} · "
            f"{len(concepts)} indicator(s) · {len(areas)} area(s)"
        )
        if not force_refresh and cache.exists_source(**args):
            if progress_callback is not None:
                progress_callback(f"Loading provider cache · {range_label}")
            panel = cache.load_source(**args)
            provenance = cache.source_provenance(**args)
            query_errors = [
                item for item in provenance if item.get("status") == "error"
            ]
            cache_hits.append(True)
        else:
            if progress_callback is not None and provider != "imf":
                progress_callback(f"Fetching provider data · {range_label}")
            panel = fetch()
            query_errors = fetch.query_errors
            provenance = [*fetch.query_provenance, *query_errors]
            cache_hits.append(False)
            if not panel.empty:
                if progress_callback is not None:
                    progress_callback(f"Saving provider response cache · {range_label}")
                cache.save_source(panel, **args, provenance=provenance)

        cache.record_coverage_checks(
            source_name,
            frequency,
            concepts,
            areas,
            start,
            end,
            provenance,
        )
        enriched_provenance = _attach_series_metadata(
            provider, frequency, concepts, provenance
        )
        mapped_concepts = [concept for concept in concepts if concept in panel]
        mapper = mapper_for(provider, frequency)
        observations = mapper.map(panel, frequency=frequency, concepts=mapped_concepts)
        if not observations.empty:
            total_rows += len(observations)
            returned.update(observations["concept"].astype(str))
            canonical_panel = mapper.to_panel(observations)
            if progress_callback is not None:
                progress_callback(
                    f"Writing {len(observations):,} observation row(s) to "
                    f"{provider.upper()} database · {frequency_label} · {start}–{end}"
                )
            series.save_source(canonical_panel, **args, provenance=enriched_provenance)
        elif progress_callback is not None:
            progress_callback(
                f"No mapped observations · {provider.upper()} · "
                f"{frequency_label} · {start}–{end}"
            )
        errors.extend(_format_query_error(item) for item in query_errors)

    returned_concepts = tuple(
        concept for concept in requested_concepts if concept in returned
    )
    missing_concepts = tuple(
        concept for concept in requested_concepts if concept not in returned
    )
    if errors and total_rows:
        state = "partial"
    elif errors:
        state = "failed"
    elif not total_rows:
        state = "no_data"
    elif missing_concepts:
        state = "partial"
    elif cache_hits and all(cache_hits):
        state = "cached"
    else:
        state = "updated"
    return ProviderUpdateResult(
        provider=provider,
        frequency=frequency,
        state=state,
        rows=total_rows,
        cache_hit=bool(cache_hits) and all(cache_hits),
        message=(
            f"Checked {len(planned_ranges)} gap or refresh interval(s); "
            f"stored {total_rows} observation row(s)."
            + (f" {len(errors)} request error(s) recorded." if errors else "")
        ),
        requested_concepts=tuple(requested_concepts),
        returned_concepts=returned_concepts,
        missing_concepts=missing_concepts,
        errors=tuple(errors),
    )


def _scoped_request(
    provider: str,
    frequency: str,
    request: AnnualDataRequest | QuarterlyDataRequest,
    *,
    areas: list[str],
    concepts: list[str],
    start: str,
    end: str | None,
) -> AnnualDataRequest | QuarterlyDataRequest:
    """Build the existing request contract for one compatible gap batch."""
    if frequency == "A":
        if not isinstance(request, AnnualDataRequest):
            raise TypeError("Annual provider requests require AnnualDataRequest.")
        return replace(
            request,
            groups=tuple(areas),
            start=start,
            end=end,
            indicators=tuple(concepts) if provider == "imf" else request.indicators,
        )
    if not isinstance(request, QuarterlyDataRequest):
        raise TypeError("Quarterly provider requests require QuarterlyDataRequest.")
    return replace(
        request,
        groups=tuple(areas),
        start=start,
        end=end,
        indicators=tuple(concepts) if provider == "imf" else request.indicators,
        oecd_indicators=(
            tuple(concepts) if provider == "oecd" else request.oecd_indicators
        ),
    )


def _provider_request(
    provider: str,
    frequency: str,
    request: AnnualDataRequest | QuarterlyDataRequest,
) -> tuple[str, list[str], list[str], str, str | None, _ProviderFetch]:
    """Build the fetch call and cache identity for one provider layer."""
    areas = list(
        dict.fromkeys(area for group in request.groups for area in resolve_areas(group))
    )
    start = str(request.start)
    end = str(request.end) if request.end else None
    configured_source = source_name(provider, frequency)
    catalog = series_for(provider, frequency)

    fetcher: BaseFetcher
    callback: Callable[[], pd.DataFrame]
    if provider == "imf":
        concepts = _select_catalog_series(catalog, request.indicators, frequency)
        if frequency == "A":
            fetcher = ImfAnnualFetcher()
            callback = partial(fetcher.fetch, concepts, areas, start, end)
        else:
            if not isinstance(request, QuarterlyDataRequest):
                raise TypeError(
                    "Quarterly provider requests require QuarterlyDataRequest."
                )
            fetcher = ImfQuarterlyFetcher()
            callback = partial(
                fetcher.fetch, concepts, areas, start, end, frequency="Q"
            )
    else:
        selection = (
            request.oecd_indicators
            if provider == "oecd"
            and frequency == "Q"
            and isinstance(request, QuarterlyDataRequest)
            else "all"
        )
        concepts = _select_catalog_series(catalog, selection, frequency)
        if provider == "bis":
            fetcher = BisFetcher()
        elif frequency == "A":
            fetcher = OecdAnnualFetcher()
        else:
            fetcher = OecdQuarterlyFetcher()
        callback = partial(
            fetcher.fetch,
            concepts=concepts,
            ref_areas=areas,
            start_period=start,
            end_period=end,
            frequency=frequency,
        )
    return (
        configured_source,
        areas,
        concepts,
        start,
        end,
        _ProviderFetch(callback, fetcher),
    )


def _select_catalog_series(
    catalog: Sequence[IndicatorSpec],
    selection: str | Sequence[str],
    frequency: str,
) -> list[str]:
    """Resolve the UI's default/all/custom choice from configured series."""
    if selection == "all":
        return [spec.code for spec in catalog]
    if selection == "default":
        flag = "is_default_annual" if frequency == "A" else "is_default_quarterly"
        return [spec.code for spec in catalog if getattr(spec, flag)]
    available = {spec.code for spec in catalog}
    selected = list(selection)
    unknown = [concept for concept in selected if concept not in available]
    if unknown:
        raise KeyError(f"Series are not configured for {frequency}: {unknown}")
    return selected


def _attach_series_metadata(
    provider: str,
    frequency: str,
    concepts: list[str],
    provenance: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Attach the registry definition for each concept to its query record."""
    metadata = {
        spec.code: asdict(spec)
        for spec in series_for(provider, frequency)
        if spec.code in concepts
    }
    enriched = []
    for item in provenance:
        record = dict(item)
        requested_concepts = record.get("concepts")
        requested = (
            requested_concepts
            if isinstance(requested_concepts, (list, tuple))
            else [record.get("concept", "")]
        )
        record["series_metadata"] = {
            str(concept): metadata[str(concept)]
            for concept in requested
            if str(concept) in metadata
        }
        enriched.append(record)
    return enriched


def _format_query_error(item: Mapping[str, object]) -> str:
    concept_values = item.get("concepts", [])
    area_values = item.get("areas", [])
    concepts = (
        ", ".join(str(value) for value in concept_values)
        if isinstance(concept_values, (list, tuple))
        else str(concept_values)
    )
    areas = (
        ", ".join(str(value) for value in area_values)
        if isinstance(area_values, (list, tuple))
        else str(area_values)
    )
    dataset = str(item.get("dataset", "provider request"))
    message = str(item.get("error", "request failed"))
    return f"{dataset} [{concepts}; {areas}]: {message}"
