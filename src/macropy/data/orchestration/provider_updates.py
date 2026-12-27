"""Explicit provider update orchestration for the MacroPy Data tab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from macropy.config.data.config_group_helpers import resolve_areas
from macropy.data.catalog import series_for, source_name
from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.fetchers.bis.fetcher_bis import BisFetcher
from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetchers.oecd.fetcher_oecd import OecdFetcher
from macropy.data.mapping import mapper_for
from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache

__all__ = ["ProviderUpdateResult", "update_provider", "update_all_providers"]

PROVIDERS = ("imf", "bis", "oecd")


@dataclass(frozen=True)
class ProviderUpdateResult:
    provider: str
    frequency: str
    state: str
    rows: int = 0
    cache_hit: bool = False
    message: str = ""


def update_provider(
    provider: str,
    annual_request: AnnualDataRequest,
    quarterly_request: QuarterlyDataRequest,
    cache: ProviderPanelCache,
    series: ProviderIndicatorStore,
    *,
    force_refresh: bool = False,
) -> list[ProviderUpdateResult]:
    """Update one provider's configured annual and quarterly indicator layers."""
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider}")
    results = []
    for frequency, request in (("A", annual_request), ("Q", quarterly_request)):
        try:
            source_name, areas, concepts, start, end, fetch = _provider_request(
                provider, frequency, request
            )
            args = {
                "source_name": source_name,
                "ref_areas": areas,
                "concepts": concepts,
                "start_period": start,
                "end_period": end,
                "frequency": frequency,
            }
            if not force_refresh and cache.exists_source(**args):
                panel = cache.load_source(**args)
                cache_hit = True
            else:
                panel = fetch()
                cache_hit = False
            mapper = mapper_for(provider, frequency)
            mapped_concepts = [concept for concept in concepts if concept in panel]
            observations = mapper.map(
                panel, frequency=frequency, concepts=mapped_concepts
            )
            if observations.empty:
                raise ValueError("Provider returned no indicator observations.")
            if not cache_hit:
                cache.save_source(panel, **args)
            canonical_panel = mapper.to_panel(observations)
            series.save_source(canonical_panel, **args)
            results.append(
                ProviderUpdateResult(
                    provider,
                    frequency,
                    "cached" if cache_hit else "updated",
                    len(observations),
                    cache_hit,
                    (
                        "Loaded, mapped, and stored cached provider observations."
                        if cache_hit
                        else "Fetched, mapped, cached, and stored indicator observations."
                    ),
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
) -> dict[str, list[ProviderUpdateResult]]:
    """Update all providers independently, preserving successful results."""
    return {
        provider: update_provider(
            provider,
            annual_request,
            quarterly_request,
            cache,
            series,
            force_refresh=force_refresh,
        )
        for provider in PROVIDERS
    }


def _provider_request(
    provider: str,
    frequency: str,
    request: AnnualDataRequest | QuarterlyDataRequest,
) -> tuple[str, list[str], list[str], str, str | None, Callable[[], pd.DataFrame]]:
    areas = list(
        dict.fromkeys(area for group in request.groups for area in resolve_areas(group))
    )
    if frequency == "A":
        start = str(request.start)
        end = str(request.end) if request.end else None
        selected = request.indicators
        if provider == "imf":
            catalog = series_for(provider, frequency)
            concepts = _select_catalog_series(catalog, selected, frequency)
            fetcher = ImfAnnualFetcher()
            configured_source = source_name(provider, frequency)
            fetch = lambda: fetcher.fetch(concepts, areas, start, end)
        else:
            configured_source = source_name(provider, frequency)
            concepts = [spec.code for spec in series_for(provider, frequency)]
            fetcher = BisFetcher() if provider == "bis" else OecdFetcher()
            fetch = lambda: fetcher.fetch(
                concepts=concepts,
                ref_areas=areas,
                start_period=start,
                end_period=end,
                frequency="A",
            )
    else:
        start = str(request.start)
        end = str(request.end) if request.end else None
        selected = request.indicators
        if provider == "imf":
            catalog = series_for(provider, frequency)
            concepts = _select_catalog_series(catalog, selected, frequency)
            fetcher = ImfQuarterlyFetcher()
            configured_source = source_name(provider, frequency)
            fetch = lambda: fetcher.fetch(concepts, areas, start, end, frequency="Q")
        else:
            configured_source = source_name(provider, frequency)
            concepts = [spec.code for spec in series_for(provider, frequency)]
            fetcher = BisFetcher() if provider == "bis" else OecdFetcher()
            fetch = lambda: fetcher.fetch(
                concepts=concepts,
                ref_areas=areas,
                start_period=start,
                end_period=end,
                frequency="Q",
            )
    return configured_source, areas, concepts, start, end, fetch


def _select_catalog_series(catalog, selection, frequency: str) -> list[str]:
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
