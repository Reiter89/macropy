"""Normalized provider indicator-series storage for the local application."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence, cast

import pandas as pd

from macropy.app.storage import get_storage_paths

__all__ = ["ProviderIndicatorStore"]


def _serialise_provenance_metadata(
    item: Mapping[str, object], concept: str, area: str
) -> str:
    """Encode query provenance with metadata scoped to one concept-area row."""
    metadata_record = dict(item)
    series_metadata = item.get("series_metadata")
    if isinstance(series_metadata, Mapping):
        metadata_record["series_metadata"] = dict(series_metadata.get(str(concept), {}))
    metadata_record["concept"] = str(concept)
    metadata_record["area"] = str(area)
    return json.dumps(metadata_record, ensure_ascii=False, default=str)


class ProviderIndicatorStore:
    """Store provider observations as frequency-aware indicator series.

    Each provider database contains one normalized observation table. Request
    payloads and cache freshness live in the separate provider-panel cache.
    """

    def __init__(
        self, home_root: Path | None = None, *, read_only: bool = False
    ) -> None:
        self._paths = get_storage_paths(home_root)
        self._read_only = read_only

    @property
    def read_only(self) -> bool:
        """Whether this store is restricted to analysis-time reads."""
        return self._read_only

    def exists_source(self, **request: object) -> bool:
        source_name = str(request["source_name"])
        database = self._provider_database(self._normalise_provider(source_name))
        if not database.is_file():
            return False
        raw_concepts = request.get("concepts")
        raw_areas = request.get("ref_areas")
        concepts = (
            tuple(str(value) for value in raw_concepts)
            if isinstance(raw_concepts, Sequence)
            and not isinstance(raw_concepts, (str, bytes))
            else ()
        )
        areas = (
            tuple(str(value) for value in raw_areas)
            if isinstance(raw_areas, Sequence)
            and not isinstance(raw_areas, (str, bytes))
            else ()
        )
        frequency = str(request.get("frequency") or "A").upper()
        start = str(request.get("start_period") or "")
        end = str(request.get("end_period") or "")
        if not concepts or not areas:
            return False
        with closing(sqlite3.connect(database)) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='indicator_series'"
            ).fetchone()
            if table is None:
                return False
            rows = connection.execute(
                f"""SELECT DISTINCT concept, ref_area FROM indicator_series
                    WHERE source_name=? AND frequency=?
                      AND concept IN ({",".join("?" for _ in concepts)})
                      AND ref_area IN ({",".join("?" for _ in areas)})
                      AND (?='' OR time_period>=?) AND (?='' OR time_period<=?)
                      AND value IS NOT NULL""",
                (source_name, frequency, *concepts, *areas, start, start, end, end),
            ).fetchall()
        return bool(rows)

    def load_source(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        database = self._provider_database(self._normalise_provider(source_name))
        if not database.is_file():
            raise FileNotFoundError(f"No indicator database found for {source_name}.")
        query_concepts = tuple(str(value) for value in concepts)
        query_areas = tuple(str(value) for value in ref_areas)
        start = str(start_period or "")
        end = str(end_period or "")
        with closing(sqlite3.connect(database)) as connection:
            rows = connection.execute(
                f"""SELECT concept, ref_area, time_period, value, is_forecast
                    FROM (
                        SELECT concept, ref_area, time_period, value, is_forecast,
                               ROW_NUMBER() OVER (
                                   PARTITION BY concept, ref_area, time_period
                                   ORDER BY fetched_at DESC
                               ) AS recency
                        FROM indicator_series
                        WHERE source_name=? AND frequency=?
                          AND concept IN ({",".join("?" for _ in query_concepts)})
                          AND ref_area IN ({",".join("?" for _ in query_areas)})
                          AND (?='' OR time_period>=?)
                          AND (?='' OR time_period<=?)
                    ) WHERE recency=1
                    ORDER BY ref_area, time_period, concept""",
                (
                    source_name,
                    (frequency or "A").upper(),
                    *query_concepts,
                    *query_areas,
                    start,
                    start,
                    end,
                    end,
                ),
            ).fetchall()
        if not rows:
            raise FileNotFoundError(
                f"No stored indicator series found for {source_name}."
            )
        frame = pd.DataFrame(
            rows,
            columns=["CONCEPT", "REF_AREA", "TIME_PERIOD", "VALUE", "IS_FORECAST"],
        )
        frame = frame.loc[frame["VALUE"].notna()]
        panel = frame.pivot(
            index=["REF_AREA", "TIME_PERIOD"], columns="CONCEPT", values="VALUE"
        ).reset_index()
        panel.columns.name = None
        if frame["IS_FORECAST"].any():
            forecast = frame.groupby(["REF_AREA", "TIME_PERIOD"])["IS_FORECAST"].max()
            panel["is_forecast"] = [
                bool(forecast.get((area, period), 0))
                for area, period in zip(
                    panel["REF_AREA"], panel["TIME_PERIOD"], strict=False
                )
            ]
        if frequency and frequency.upper() == "Q":
            panel["TIME_PERIOD"] = pd.PeriodIndex(panel["TIME_PERIOD"], freq="Q")
        return panel

    def save_source(
        self,
        panel: pd.DataFrame,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        frequency: str | None = None,
        provenance: Sequence[Mapping[str, object]] = (),
    ) -> Path:
        if self._read_only:
            raise PermissionError("Indicator-series store is read-only.")
        if panel.empty:
            raise ValueError("Refusing to persist an empty indicator panel.")
        database = self._provider_database(self._normalise_provider(source_name))
        database.parent.mkdir(parents=True, exist_ok=True)
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        indicator_columns = [
            column
            for column in panel.columns
            if column not in {"REF_AREA", "TIME_PERIOD", "is_forecast"}
        ]
        rows = []
        for raw_item in panel.to_dict(orient="records"):
            item = cast(dict[str, object], raw_item)
            period = str(item["TIME_PERIOD"])
            forecast_value = item.get("is_forecast", False)
            forecast = int(bool(forecast_value) if pd.notna(forecast_value) else False)
            for concept in indicator_columns:
                value = item.get(concept)
                rows.append(
                    (
                        source_name,
                        (frequency or "A").upper(),
                        str(concept),
                        str(item["REF_AREA"]),
                        period,
                        None if pd.isna(value) else float(cast(float, value)),
                        forecast,
                        fetched_at,
                    )
                )
        with closing(sqlite3.connect(database)) as connection:
            existing_tables = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if existing_tables and not any(
                row[0] == "indicator_series" for row in existing_tables
            ):
                raise sqlite3.DatabaseError(
                    f"Refusing to write into unrecognized provider database: {database}"
                )
            connection.execute("""CREATE TABLE IF NOT EXISTS indicator_series (
                    source_name TEXT NOT NULL,
                    frequency TEXT NOT NULL,
                    concept TEXT NOT NULL,
                    ref_area TEXT NOT NULL,
                    time_period TEXT NOT NULL,
                    value REAL,
                    is_forecast INTEGER NOT NULL DEFAULT 0,
                    fetched_at TEXT NOT NULL,
                    PRIMARY KEY (source_name, frequency, concept, ref_area, time_period)
                )""")
            replacing = (
                connection.execute(
                    f"""SELECT 1 FROM indicator_series
                        WHERE source_name=? AND frequency=?
                          AND concept IN ({",".join("?" for _ in indicator_columns)})
                          AND ref_area IN ({",".join("?" for _ in ref_areas)})
                          AND (?='' OR time_period>=?)
                          AND (?='' OR time_period<=?) LIMIT 1""",
                    (
                        source_name,
                        (frequency or "A").upper(),
                        *indicator_columns,
                        *ref_areas,
                        str(start_period or ""),
                        str(start_period or ""),
                        str(end_period or ""),
                        str(end_period or ""),
                    ),
                ).fetchone()
                is not None
            )
            connection.commit()
        if replacing:
            from macropy.app.backups import create_backup

            create_backup(database)
        with closing(sqlite3.connect(database)) as connection:
            connection.executemany(
                """INSERT INTO indicator_series
                   (source_name, frequency, concept, ref_area, time_period,
                    value, is_forecast, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_name, frequency, concept, ref_area, time_period)
                   DO UPDATE SET value=excluded.value,
                                 is_forecast=excluded.is_forecast,
                                 fetched_at=excluded.fetched_at""",
                rows,
            )
            connection.execute("""CREATE TABLE IF NOT EXISTS provider_provenance (
                       source_name TEXT NOT NULL,
                       frequency TEXT NOT NULL,
                       concept TEXT NOT NULL,
                       ref_area TEXT NOT NULL,
                       request_key TEXT NOT NULL,
                       request_url TEXT NOT NULL DEFAULT '',
                       metadata_json TEXT NOT NULL,
                       fetched_at TEXT NOT NULL,
                       PRIMARY KEY (
                           source_name, frequency, concept, ref_area, request_key
                       )
                   )""")
            provenance_rows = []
            for provenance_item in provenance:
                raw_concepts = provenance_item.get("concepts")
                raw_areas = provenance_item.get("areas")
                concepts = (
                    raw_concepts
                    if isinstance(raw_concepts, (list, tuple))
                    else [str(provenance_item.get("concept", ""))]
                )
                areas = (
                    raw_areas
                    if isinstance(raw_areas, (list, tuple))
                    else [str(provenance_item.get("area", ""))]
                )
                key = str(provenance_item.get("request_key", ""))
                if not key:
                    continue
                for concept in concepts:
                    for area in areas:
                        if not concept or not area:
                            continue
                        provenance_rows.append(
                            (
                                source_name,
                                (frequency or "A").upper(),
                                str(concept),
                                str(area),
                                key,
                                str(provenance_item.get("request_url", "")),
                                _serialise_provenance_metadata(
                                    provenance_item, str(concept), str(area)
                                ),
                                fetched_at,
                            )
                        )
            if provenance_rows:
                connection.executemany(
                    """INSERT INTO provider_provenance
                       (source_name, frequency, concept, ref_area, request_key,
                        request_url, metadata_json, fetched_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(source_name, frequency, concept, ref_area, request_key)
                       DO UPDATE SET request_url=excluded.request_url,
                                     metadata_json=excluded.metadata_json,
                                     fetched_at=excluded.fetched_at""",
                    provenance_rows,
                )
            connection.commit()
        return database

    def entries(self, provider: str) -> list[dict[str, object]]:
        database = self._provider_database(provider)
        if not database.is_file():
            return []
        with closing(sqlite3.connect(database)) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='indicator_series'"
            ).fetchone()
            if table is None:
                return []
            rows = connection.execute("""SELECT source_name, frequency, MAX(fetched_at),
                          COUNT(DISTINCT ref_area), COUNT(DISTINCT concept),
                          MIN(time_period), MAX(time_period), COUNT(*)
                   FROM indicator_series GROUP BY source_name, frequency
                   ORDER BY MAX(fetched_at) DESC""").fetchall()
        return [
            {
                "source": source,
                "frequency": frequency,
                "fetched_at": fetched,
                "countries": countries,
                "indicators": concepts,
                "first_period": first_period,
                "latest_period": latest_period,
                "rows": rows_count,
            }
            for source, frequency, fetched, countries, concepts, first_period, latest_period, rows_count in rows
        ]

    def coverage(self, provider: str) -> pd.DataFrame:
        """Return stored country-period coverage by provider concept."""
        database = self._provider_database(self._normalise_provider(provider))
        columns = [
            "source_name",
            "frequency",
            "concept",
            "ref_area",
            "first_period",
            "last_period",
            "observations",
        ]
        if not database.is_file():
            return pd.DataFrame(columns=columns)
        with closing(sqlite3.connect(database)) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='indicator_series'"
            ).fetchone()
            if table is None:
                return pd.DataFrame(columns=columns)
            rows = connection.execute(
                """SELECT source_name, frequency, concept, ref_area,
                          MIN(time_period), MAX(time_period), COUNT(value)
                   FROM indicator_series
                   GROUP BY source_name, frequency, concept, ref_area
                   ORDER BY frequency, concept, ref_area"""
            ).fetchall()
        return pd.DataFrame(rows, columns=columns)

    def observation_periods(
        self,
        source_name: str,
        frequency: str,
        concepts: Sequence[str],
        ref_areas: Sequence[str],
    ) -> dict[tuple[str, str], list[str]]:
        """Return stored non-null periods by requested concept and area."""
        result: dict[tuple[str, str], list[str]] = {}
        if not concepts or not ref_areas:
            return result
        database = self._provider_database(self._normalise_provider(source_name))
        if not database.is_file():
            return result
        with closing(sqlite3.connect(database)) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='indicator_series'"
            ).fetchone()
            if table is None:
                return result
            rows = connection.execute(
                f"""SELECT concept, ref_area, time_period FROM indicator_series
                    WHERE source_name=? AND frequency=? AND value IS NOT NULL
                      AND concept IN ({",".join("?" for _ in concepts)})
                      AND ref_area IN ({",".join("?" for _ in ref_areas)})
                    ORDER BY concept, ref_area, time_period""",
                (source_name, frequency.upper(), *concepts, *ref_areas),
            ).fetchall()
        for concept, area, period in rows:
            result.setdefault((str(concept), str(area)), []).append(str(period))
        return result

    def provenance(self, provider: str) -> pd.DataFrame:
        """Return saved provider request keys and their source dimensions."""
        database = self._provider_database(self._normalise_provider(provider))
        columns = [
            "source_name",
            "frequency",
            "concept",
            "ref_area",
            "request_key",
            "request_url",
            "metadata_json",
            "fetched_at",
        ]
        if not database.is_file():
            return pd.DataFrame(columns=columns)
        with closing(sqlite3.connect(database)) as connection:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='provider_provenance'"
            ).fetchone()
            if table is None:
                return pd.DataFrame(columns=columns)
            rows = connection.execute(
                """SELECT source_name, frequency, concept, ref_area,
                          request_key, request_url, metadata_json, fetched_at
                   FROM provider_provenance ORDER BY fetched_at DESC, concept, ref_area"""
            ).fetchall()
        return pd.DataFrame(rows, columns=columns)

    def validate_database(self, path: Path) -> None:
        with closing(
            sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        ) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise sqlite3.DatabaseError(
                    f"SQLite integrity check failed: {integrity}"
                )
            columns = {
                row[1]
                for row in connection.execute('PRAGMA table_info("indicator_series")')
            }
        required = {
            "source_name",
            "frequency",
            "concept",
            "ref_area",
            "time_period",
            "value",
            "is_forecast",
            "fetched_at",
        }
        missing = required - columns
        if missing:
            raise sqlite3.DatabaseError(
                "Indicator database is missing columns: " + ", ".join(sorted(missing))
            )

    def _provider_database(self, provider: str) -> Path:
        name = self._normalise_provider(provider)
        return self._paths[f"{name}_database"]

    @staticmethod
    def _normalise_provider(source_name: str) -> str:
        upper_name = source_name.upper()
        for provider in ("IMF", "BIS", "OECD"):
            if upper_name.startswith(provider):
                return provider.lower()
        if source_name.lower() in {"imf", "bis", "oecd"}:
            return source_name.lower()
        raise ValueError(f"Unsupported MacroPy data source: {source_name}")
