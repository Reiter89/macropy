"""Unit tests for provider update orchestration without network or disk IO."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.orchestration import provider_updates
from macropy.data.orchestration.provider_updates import (
    ProviderUpdateResult,
    _ProviderFetch,
)


class MemoryCache:
    def __init__(
        self,
        *,
        hit: bool = False,
        panels: dict[str, pd.DataFrame] | None = None,
        provenance: dict[str, list[dict[str, object]]] | None = None,
    ) -> None:
        self.hit = hit
        self.panels = panels or {}
        self.provenance = provenance or {}
        self.saved: list[dict[str, object]] = []
        self.loaded: list[str] = []

    def exists_source(self, **_request: object) -> bool:
        return self.hit

    def load_source(self, **request: object) -> pd.DataFrame:
        frequency = str(request["frequency"])
        self.loaded.append(frequency)
        return self.panels[frequency]

    def source_provenance(self, **request: object) -> list[dict[str, object]]:
        return self.provenance.get(str(request["frequency"]), [])

    def coverage_checks(
        self, *_args: object, **_request: object
    ) -> dict[tuple[str, str], list]:
        return {}

    def record_coverage_checks(self, *_args: object, **_kwargs: object) -> int:
        return 0

    def save_source(self, panel: pd.DataFrame, **request: object) -> None:
        self.saved.append({"panel": panel, **request})


class MemorySeries:
    def __init__(self) -> None:
        self.saved: list[dict[str, object]] = []

    def save_source(self, panel: pd.DataFrame, **request: object) -> None:
        self.saved.append({"panel": panel, **request})

    def observation_periods(self, *_args: object) -> dict[tuple[str, str], list[str]]:
        return {}


def test_update_provider_fetches_maps_and_stores_annual_and_quarterly(
    monkeypatch,
) -> None:
    annual_concept = "NGDP_R"
    quarterly_concept = "NGDP_R"
    panels = {
        "A": pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": ["2024"], annual_concept: [10.0]}
        ),
        "Q": pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": ["2024Q1"],
                quarterly_concept: [11.0],
            }
        ),
    }

    def request(_provider, frequency, _request):
        concept = annual_concept if frequency == "A" else quarterly_concept
        fetcher = SimpleNamespace(query_provenance=[], query_errors=[])
        fetch = _ProviderFetch(lambda: panels[frequency], fetcher)
        return "IMF", ["US"], [concept], "2024", None, fetch

    monkeypatch.setattr(provider_updates, "_provider_request", request)
    cache = MemoryCache()
    series = MemorySeries()

    results = provider_updates.update_provider(
        "imf", AnnualDataRequest(), QuarterlyDataRequest(), cache, series
    )

    assert [result.state for result in results] == ["updated", "updated"]
    assert [result.rows for result in results] == [1, 1]
    assert [result.returned_concepts for result in results] == [(annual_concept,)] * 2
    assert [entry["frequency"] for entry in cache.saved] == ["A", "Q"]
    assert [entry["frequency"] for entry in series.saved] == ["A", "Q"]
    assert list(series.saved[1]["panel"]["REF_AREA"]) == ["US"]


def test_update_provider_can_recheck_annual_without_quarterly(monkeypatch) -> None:
    called_frequencies = []

    def request(_provider, frequency, _request):
        called_frequencies.append(frequency)
        panel = pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": ["2024"], "GDP": [10.0]}
        )
        fetcher = SimpleNamespace(query_provenance=[], query_errors=[])
        return (
            "IMF",
            ["US"],
            ["GDP"],
            "2024",
            None,
            _ProviderFetch(lambda: panel, fetcher),
        )

    monkeypatch.setattr(provider_updates, "_provider_request", request)

    results = provider_updates.update_provider(
        "imf",
        AnnualDataRequest(),
        QuarterlyDataRequest(),
        MemoryCache(),
        MemorySeries(),
        frequencies=("A",),
    )

    assert called_frequencies == ["A"]
    assert [result.frequency for result in results] == ["A"]


def test_update_provider_skips_paused_bis_without_touching_storage() -> None:
    cache = MemoryCache()
    series = MemorySeries()

    results = provider_updates.update_provider(
        "bis", AnnualDataRequest(), QuarterlyDataRequest(), cache, series
    )

    assert [result.state for result in results] == ["skipped", "skipped"]
    assert not cache.saved
    assert not series.saved


def test_update_provider_rechecks_uncovered_history_instead_of_using_cache(
    monkeypatch,
) -> None:
    panels = {
        "A": pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": ["2024"], "NGDP_R": [10.0]}
        ),
        "Q": pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": ["2024Q1"], "NGDP_R": [11.0]}
        ),
    }
    fetch_calls = []

    def request(_provider, frequency, _request):
        fetcher = SimpleNamespace(query_provenance=[], query_errors=[])
        fetch = _ProviderFetch(
            lambda: (fetch_calls.append(frequency), panels[frequency])[1], fetcher
        )
        return "IMF", ["US"], ["NGDP_R"], "2024", None, fetch

    monkeypatch.setattr(provider_updates, "_provider_request", request)
    cache = MemoryCache(hit=True, panels=panels)
    series = MemorySeries()

    results = provider_updates.update_provider(
        "imf", AnnualDataRequest(), QuarterlyDataRequest(), cache, series
    )

    assert [result.state for result in results] == ["updated", "updated"]
    assert not any(result.cache_hit for result in results)
    assert cache.loaded == []
    assert fetch_calls == ["A", "Q"]
    assert [entry["frequency"] for entry in cache.saved] == ["A", "Q"]
    assert [entry["frequency"] for entry in series.saved] == ["A", "Q"]


def test_update_provider_stores_partial_results_and_reports_request_errors(
    monkeypatch,
) -> None:
    panels = {
        "A": pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": ["2024"],
                "NGDP_R": [10.0],
                "PCPI": [102.0],
            }
        ),
        "Q": pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": ["2024Q1"], "NGDP_R": [11.0]}
        ),
    }

    def request(_provider, frequency, _request):
        query_errors = (
            [
                {
                    "dataset": "QNEA",
                    "concepts": ["PCPI"],
                    "areas": ["US"],
                    "error": "simulated request timeout",
                }
            ]
            if frequency == "Q"
            else []
        )
        fetcher = SimpleNamespace(query_provenance=[], query_errors=query_errors)
        fetch = _ProviderFetch(lambda: panels[frequency], fetcher)
        return "IMF", ["US"], ["NGDP_R", "PCPI"], "2024", None, fetch

    monkeypatch.setattr(provider_updates, "_provider_request", request)
    cache = MemoryCache()
    series = MemorySeries()

    results = provider_updates.update_provider(
        "imf",
        AnnualDataRequest(indicators=("NGDP_R", "PCPI")),
        QuarterlyDataRequest(indicators=("NGDP_R", "PCPI")),
        cache,
        series,
    )

    annual, quarterly = results
    assert annual.state == "updated"
    assert quarterly.state == "partial"
    assert quarterly.returned_concepts == ("NGDP_R",)
    assert quarterly.missing_concepts == ("PCPI",)
    assert quarterly.errors == ("QNEA [PCPI; US]: simulated request timeout",)
    assert [entry["frequency"] for entry in cache.saved] == ["A", "Q"]
    assert [entry["frequency"] for entry in series.saved] == ["A", "Q"]


def test_update_provider_reports_no_data_when_responses_are_empty(monkeypatch) -> None:
    empty_panels = {
        frequency: pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "NGDP_R"])
        for frequency in ("A", "Q")
    }

    def request(_provider, frequency, _request):
        fetcher = SimpleNamespace(query_provenance=[], query_errors=[])
        return (
            "IMF",
            ["US"],
            ["NGDP_R"],
            "2024",
            None,
            _ProviderFetch(lambda: empty_panels[frequency], fetcher),
        )

    monkeypatch.setattr(provider_updates, "_provider_request", request)
    cache = MemoryCache()
    series = MemorySeries()

    results = provider_updates.update_provider(
        "imf", AnnualDataRequest(), QuarterlyDataRequest(), cache, series
    )

    assert [result.state for result in results] == ["no_data", "no_data"]
    assert all(result.missing_concepts == ("NGDP_R",) for result in results)
    assert not cache.saved
    assert not series.saved


def test_update_provider_reports_failed_when_all_requests_fail(monkeypatch) -> None:
    empty_panels = {
        frequency: pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "NGDP_R"])
        for frequency in ("A", "Q")
    }

    def request(_provider, frequency, _request):
        error = {
            "dataset": "QNEA",
            "concepts": ["NGDP_R"],
            "areas": ["US"],
            "error": "simulated provider outage",
        }
        fetcher = SimpleNamespace(query_provenance=[], query_errors=[error])
        return (
            "IMF",
            ["US"],
            ["NGDP_R"],
            "2024",
            None,
            _ProviderFetch(lambda: empty_panels[frequency], fetcher),
        )

    monkeypatch.setattr(provider_updates, "_provider_request", request)
    cache = MemoryCache()
    series = MemorySeries()

    results = provider_updates.update_provider(
        "imf", AnnualDataRequest(), QuarterlyDataRequest(), cache, series
    )

    assert [result.state for result in results] == ["failed", "failed"]
    assert all(
        result.errors == ("QNEA [NGDP_R; US]: simulated provider outage",)
        for result in results
    )
    assert not cache.saved
    assert not series.saved


def test_update_all_providers_preserves_independent_provider_results(
    monkeypatch,
) -> None:
    calls: list[tuple[str, bool]] = []

    def update_one(
        provider,
        _annual_request,
        _quarterly_request,
        _cache,
        _series,
        *,
        force_refresh=False,
    ):
        calls.append((provider, force_refresh))
        state = {"imf": "failed", "bis": "skipped", "oecd": "updated"}[provider]
        return [ProviderUpdateResult(provider=provider, frequency="A", state=state)]

    monkeypatch.setattr(provider_updates, "update_provider", update_one)

    results = provider_updates.update_all_providers(
        AnnualDataRequest(),
        QuarterlyDataRequest(),
        MemoryCache(),
        MemorySeries(),
        force_refresh=True,
    )

    assert calls == [("imf", True), ("bis", True), ("oecd", True)]
    assert [results[provider][0].state for provider in ("imf", "bis", "oecd")] == [
        "failed",
        "skipped",
        "updated",
    ]
