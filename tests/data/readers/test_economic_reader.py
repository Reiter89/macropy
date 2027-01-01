"""Preserved FRED request, retry and cache behavior using synthetic responses."""

from datetime import datetime

import pandas as pd
import pytest

from macropy.data.readers import EconomicDataReader, ScraperRequest


def test_fred_data_is_normalized_and_cached_without_another_request(monkeypatch):
    calls = []

    def fetch(series, start, end):
        calls.append((series, start, end))
        return pd.DataFrame({"GDP": [100.0, 101.0]})

    reader = EconomicDataReader()
    monkeypatch.setitem(reader.DATA_SOURCES, "fred", fetch)
    start, end = datetime(2020, 1, 1), datetime(2021, 1, 1)
    first = reader.get_fred_data("GDP", start, end)
    second = reader.get_fred_data("GDP", start, end)
    assert first.success and second is first
    assert first.data["gdp"].tolist() == [100.0, 101.0]
    assert calls == [("GDP", start, end)]
    assert reader.get_cache_stats()["cache_size"] == 1


def test_fred_transient_failure_preserves_retry_schedule(monkeypatch):
    attempts = []
    pauses = []

    def fetch(*args):
        attempts.append(args)
        if len(attempts) < 3:
            raise OSError("Synthetic provider failure")
        return pd.DataFrame({"GDP": [100.0]})

    reader = EconomicDataReader()
    monkeypatch.setitem(reader.DATA_SOURCES, "fred", fetch)
    monkeypatch.setattr("time.sleep", pauses.append)
    result = reader.get_fred_data("GDP", datetime(2020, 1, 1), datetime(2021, 1, 1))
    assert result.success
    assert len(attempts) == 3
    assert pauses == pytest.approx([0.1, 0.2])


def test_invalid_dates_do_not_call_provider(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Provider must not run")

    reader = EconomicDataReader()
    monkeypatch.setitem(reader.DATA_SOURCES, "fred", forbidden)
    result = reader.get_fred_data("GDP", datetime(2021, 1, 1), datetime(2020, 1, 1))
    assert not result.success
    assert result.error == "Invalid date range"


def test_generic_economic_reader_passes_dates_once(monkeypatch):
    calls = []

    def fetch(series, source, start, end, **kwargs):
        calls.append((series, source, start, end, kwargs))
        return pd.DataFrame({"Index": [99.0, 100.0]})

    monkeypatch.setattr("macropy.data.readers.reader.web.DataReader", fetch)
    reader = EconomicDataReader("oecd")
    request = ScraperRequest("TEST", datetime(2020, 1, 1), datetime(2021, 1, 1))
    result = reader.get_historical_data(request)
    assert result.success
    assert result.data["index"].tolist() == [99.0, 100.0]
    assert calls == [
        (
            "TEST",
            "oecd",
            request.start_date,
            request.end_date,
            {"retry_count": 3, "pause": 0.1},
        )
    ]
