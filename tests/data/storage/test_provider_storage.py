"""Persistence contract tests for normalized series and provider response cache."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache


@pytest.fixture
def quarterly_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "REF_AREA": ["US", "US"],
            "TIME_PERIOD": [
                pd.Period("2024Q1", freq="Q"),
                pd.Period("2024Q2", freq="Q"),
            ],
            "GDP_REAL": [100.0, 101.5],
            "is_forecast": [False, True],
        }
    )


def test_series_store_round_trip_preserves_quarters_forecasts_and_provenance(
    tmp_path, quarterly_panel
) -> None:
    store = ProviderIndicatorStore(tmp_path)
    provenance = [
        {
            "request_key": "QNEA.NGDP_R.SA.XDC.Q",
            "request_url": "https://example.invalid/imf",
            "concepts": ["GDP_REAL"],
            "areas": ["US"],
            "series_metadata": {"GDP_REAL": {"unit": "national currency"}},
        }
    ]
    request = {
        "source_name": "IMF_Q",
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }

    store.save_source(quarterly_panel, **request, provenance=provenance)

    assert store.exists_source(**request)
    loaded = store.load_source(**request)
    pd.testing.assert_frame_equal(
        loaded,
        quarterly_panel,
        check_dtype=False,
        check_like=True,
    )
    stored_provenance = store.provenance("imf")
    assert stored_provenance.loc[0, "request_key"] == provenance[0]["request_key"]
    row_metadata = json.loads(stored_provenance.loc[0, "metadata_json"])
    assert row_metadata["series_metadata"] == {"unit": "national currency"}


def test_series_store_exists_source_respects_request_dimensions_and_range(
    tmp_path, quarterly_panel
) -> None:
    store = ProviderIndicatorStore(tmp_path)
    request = {
        "source_name": "IMF_Q",
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }
    store.save_source(quarterly_panel, **request)

    assert store.exists_source(**request)
    assert not store.exists_source(**{**request, "ref_areas": ["DE"]})
    assert not store.exists_source(**{**request, "concepts": ["OTHER"]})
    assert not store.exists_source(
        **{**request, "start_period": "2024Q3", "end_period": "2024Q4"}
    )
    assert not store.exists_source(**{**request, "frequency": "A"})


def test_series_store_rejects_writes_when_read_only(tmp_path, quarterly_panel) -> None:
    store = ProviderIndicatorStore(tmp_path, read_only=True)

    with pytest.raises(PermissionError, match="read-only"):
        store.save_source(
            quarterly_panel,
            source_name="IMF_Q",
            ref_areas=["US"],
            concepts=["GDP_REAL"],
            frequency="Q",
        )


def test_series_store_refuses_unrecognized_provider_database(
    tmp_path, quarterly_panel
) -> None:
    database = tmp_path / "data" / "databases" / "imf" / "imf_history.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE legacy_panel (value REAL)")

    with pytest.raises(sqlite3.DatabaseError, match="unrecognized provider database"):
        ProviderIndicatorStore(tmp_path).save_source(
            quarterly_panel,
            source_name="IMF_Q",
            ref_areas=["US"],
            concepts=["GDP_REAL"],
            start_period="2024Q1",
            end_period="2024Q2",
            frequency="Q",
        )


def test_series_store_database_validation_accepts_saved_schema(
    tmp_path, quarterly_panel
) -> None:
    store = ProviderIndicatorStore(tmp_path)
    database = store.save_source(
        quarterly_panel,
        source_name="IMF_Q",
        ref_areas=["US"],
        concepts=["GDP_REAL"],
        frequency="Q",
    )

    store.validate_database(database)


def test_series_store_database_validation_rejects_missing_columns(tmp_path) -> None:
    database = tmp_path / "incomplete.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE indicator_series (concept TEXT)")

    with pytest.raises(sqlite3.DatabaseError, match="missing columns"):
        ProviderIndicatorStore(tmp_path).validate_database(database)


def test_series_store_database_validation_requires_existing_file(tmp_path) -> None:
    database = tmp_path / "missing.db"

    with pytest.raises(sqlite3.OperationalError):
        ProviderIndicatorStore(tmp_path).validate_database(database)


def test_series_store_backs_up_existing_data_before_replacement(
    tmp_path, quarterly_panel
) -> None:
    store = ProviderIndicatorStore(tmp_path)
    request = {
        "source_name": "IMF_Q",
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }
    store.save_source(quarterly_panel, **request)

    replacement = quarterly_panel.copy()
    replacement["GDP_REAL"] = [110.0, 111.5]
    store.save_source(replacement, **request)

    database = tmp_path / "data" / "databases" / "imf" / "imf_history.db"
    backups = list((database.parent / "backups").glob("imf_history_backup_*.db"))
    assert len(backups) == 1
    with sqlite3.connect(backups[0]) as connection:
        backup_values = connection.execute(
            "SELECT time_period, value FROM indicator_series "
            "WHERE concept='GDP_REAL' ORDER BY time_period"
        ).fetchall()
    assert backup_values == [("2024Q1", 100.0), ("2024Q2", 101.5)]

    loaded = store.load_source(**request)
    assert loaded["GDP_REAL"].tolist() == [110.0, 111.5]


def test_panel_cache_round_trip_and_history_manifest(tmp_path, quarterly_panel) -> None:
    cache = ProviderPanelCache(tmp_path)
    request = {
        "source_name": "IMF_Q",
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }
    provenance = [{"request_key": "QNEA.NGDP_R.SA.XDC.Q", "concepts": ["GDP_REAL"]}]

    cache.save_source(quarterly_panel, **request, provenance=provenance)

    assert cache.exists_source(**request)
    loaded = cache.load_source(**request)
    pd.testing.assert_frame_equal(loaded, quarterly_panel, check_dtype=False)
    assert cache.source_provenance(**request) == provenance
    manifest = json.loads(
        (tmp_path / "data/databases/imf/imf_history.json").read_text()
    )
    assert manifest["provider"] == "imf"
    assert len(manifest["response_cache"]) == 1


def test_panel_cache_rejects_empty_panels(tmp_path) -> None:
    cache = ProviderPanelCache(tmp_path)

    with pytest.raises(ValueError, match="empty provider panel"):
        cache.save_source(
            pd.DataFrame(),
            source_name="IMF_Q",
            ref_areas=["US"],
            concepts=["GDP_REAL"],
            frequency="Q",
        )


def test_panel_cache_clears_selected_coverage_frequency_only(tmp_path) -> None:
    cache = ProviderPanelCache(tmp_path)
    cache.record_coverage_checks(
        "IMF",
        "A",
        ["GDP"],
        ["US"],
        "1900",
        "2025",
        [{"status": "success", "concepts": ["GDP"], "areas": ["US"]}],
    )
    cache.record_coverage_checks(
        "IMF",
        "A",
        ["CPI"],
        ["CA"],
        "1900",
        "2025",
        [{"status": "success", "concepts": ["CPI"], "areas": ["CA"]}],
    )
    cache.record_coverage_checks(
        "IMF",
        "Q",
        ["GDP"],
        ["US"],
        "1900Q1",
        "2025Q4",
        [{"status": "success", "concepts": ["GDP"], "areas": ["US"]}],
    )

    assert (
        cache.clear_coverage_checks("IMF", "A", concepts=["GDP"], ref_areas=["US"]) == 1
    )
    assert (
        cache.clear_coverage_checks("IMF", "A", concepts=["GDP"], ref_areas=["US"]) == 0
    )
    assert cache.coverage_checks("IMF", "A", ["GDP"], ["US"]) == {}
    assert cache.coverage_checks("IMF", "A", ["CPI"], ["CA"])[("CPI", "CA")]
    assert cache.coverage_checks("IMF", "Q", ["GDP"], ["US"])[("GDP", "US")]


def test_panel_cache_ignores_old_coverage_ledger_version() -> None:
    assert (
        ProviderPanelCache._read_coverage_records(
            {
                "schema_version": 2,
                "checks": [
                    {
                        "source_name": "IMF",
                        "frequency": "A",
                        "concept": "GDP",
                        "ref_area": "US",
                    }
                ],
            }
        )
        == []
    )


def test_panel_cache_rejects_expired_and_future_fetched_at_values(
    tmp_path, quarterly_panel
) -> None:
    cache = ProviderPanelCache(tmp_path)
    request = {
        "source_name": "IMF_Q",
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }
    path = cache.save_source(quarterly_panel, **request)
    payload = json.loads(path.read_text(encoding="utf-8"))

    payload["fetched_at"] = (
        datetime.now(timezone.utc) - timedelta(hours=13)
    ).isoformat()
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not cache.exists_source(**request)

    payload["fetched_at"] = (
        datetime.now(timezone.utc) + timedelta(minutes=1)
    ).isoformat()
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not cache.exists_source(**request)


def test_panel_cache_treats_malformed_cache_file_as_missing(
    tmp_path, quarterly_panel
) -> None:
    cache = ProviderPanelCache(tmp_path)
    request = {
        "source_name": "IMF_Q",
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }
    path = cache.save_source(quarterly_panel, **request)
    path.write_text("{not json", encoding="utf-8")

    assert not cache.exists_source(**request)
    assert cache.source_provenance(**request) == []
    assert cache.entries("imf") == []


def test_panel_cache_clear_is_provider_scoped_and_history_can_be_rebuilt(
    tmp_path, quarterly_panel
) -> None:
    cache = ProviderPanelCache(tmp_path)
    request = {
        "ref_areas": ["US"],
        "concepts": ["GDP_REAL"],
        "start_period": "2024Q1",
        "end_period": "2024Q2",
        "frequency": "Q",
    }
    cache.save_source(quarterly_panel, source_name="IMF_Q", **request)
    cache.save_source(quarterly_panel, source_name="OECD_Q", **request)

    assert len(cache.entries("imf")) == 1
    assert len(cache.entries("oecd")) == 1
    assert cache.clear_provider("imf") == 1
    assert cache.clear_provider("imf") == 0
    assert cache.entries("imf") == []
    assert len(cache.entries("oecd")) == 1

    history_path = cache.rebuild_history("imf")
    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert history["response_cache"] == []
