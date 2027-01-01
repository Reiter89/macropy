"""Durable SQLite storage for daily market benchmark prices."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import cast

import pandas as pd

from macropy.app.storage import get_storage_paths
from macropy.config.data.fetchers.yahoo.config_yahoo_market import MarketSeriesSpec

__all__ = ["MarketPriceStore"]


class MarketPriceStore:
    """Store daily market observations separately from macro indicators."""

    def __init__(self, home_root: Path | None = None) -> None:
        self._database = get_storage_paths(home_root)["market_database"]

    @property
    def database_path(self) -> Path:
        return self._database

    def latest_date(self, symbol: str) -> str | None:
        if not self._database.is_file():
            return None
        with closing(sqlite3.connect(self._database)) as connection:
            row = connection.execute(
                "SELECT MAX(date) FROM market_prices WHERE symbol=?", (symbol,)
            ).fetchone()
        return str(row[0]) if row and row[0] else None

    def load(self, symbol: str) -> pd.DataFrame:
        columns = ["symbol", "date", "close", "volume"]
        if not self._database.is_file():
            return pd.DataFrame(columns=columns)
        with closing(sqlite3.connect(self._database)) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_prices'"
            ).fetchone()
            if exists is None:
                return pd.DataFrame(columns=columns)
            stored_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(market_prices)")
            }
            close_expression = (
                "COALESCE(close, adjusted_close)"
                if "close" in stored_columns and "adjusted_close" in stored_columns
                else "adjusted_close" if "adjusted_close" in stored_columns else "close"
            )
            rows = connection.execute(
                f"SELECT symbol, date, {close_expression} AS close, volume "
                "FROM market_prices WHERE symbol=? ORDER BY date",
                (symbol,),
            ).fetchall()
        return pd.DataFrame(rows, columns=columns)

    def save(self, panel: pd.DataFrame, spec: MarketSeriesSpec) -> int:
        """Upsert returned observations, backing up an existing database first."""
        if panel.empty:
            return 0
        self._database.parent.mkdir(parents=True, exist_ok=True)
        if self._database.is_file():
            from macropy.app.backups import create_backup

            create_backup(self._database)
        rows = [
            (
                str(row["symbol"]),
                str(row["date"]),
                float(cast(float, row["close"])),
                int(cast(int, row["volume"])),
            )
            for _, row in panel.iterrows()
        ]
        with closing(sqlite3.connect(self._database)) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS market_prices (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    close REAL NOT NULL,
                    volume INTEGER NOT NULL DEFAULT 0,
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (symbol, date)
                )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS market_series (
                    series_code TEXT PRIMARY KEY,
                    provider_symbol TEXT NOT NULL UNIQUE,
                    label TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    instrument_type TEXT NOT NULL,
                    exposure_area TEXT NOT NULL,
                    region TEXT NOT NULL,
                    sector TEXT NOT NULL DEFAULT '',
                    bond_segment TEXT NOT NULL DEFAULT '',
                    credit_quality TEXT NOT NULL DEFAULT '',
                    maturity_band TEXT NOT NULL DEFAULT '',
                    quote_currency TEXT NOT NULL DEFAULT '',
                    currency_hedged INTEGER,
                    price_basis TEXT NOT NULL,
                    underlying_index TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )""")
            metadata = asdict(spec)
            connection.execute(
                """INSERT INTO market_series (
                       series_code, provider_symbol, label, asset_class,
                       instrument_type, exposure_area, region, sector,
                       bond_segment, credit_quality, maturity_band, quote_currency,
                       currency_hedged, price_basis, underlying_index, description,
                       updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(series_code) DO UPDATE SET
                       provider_symbol=excluded.provider_symbol,
                       label=excluded.label,
                       asset_class=excluded.asset_class,
                       instrument_type=excluded.instrument_type,
                       exposure_area=excluded.exposure_area,
                       region=excluded.region,
                       sector=excluded.sector,
                       bond_segment=excluded.bond_segment,
                       credit_quality=excluded.credit_quality,
                       maturity_band=excluded.maturity_band,
                       quote_currency=excluded.quote_currency,
                       currency_hedged=excluded.currency_hedged,
                       price_basis=excluded.price_basis,
                       underlying_index=excluded.underlying_index,
                       description=excluded.description,
                       updated_at=CURRENT_TIMESTAMP""",
                (
                    metadata["code"],
                    metadata["provider_symbol"],
                    metadata["label"],
                    metadata["asset_class"],
                    metadata["instrument_type"],
                    metadata["exposure_area"],
                    metadata["region"],
                    metadata["sector"],
                    metadata["bond_segment"],
                    metadata["credit_quality"],
                    metadata["maturity_band"],
                    metadata["quote_currency"],
                    (
                        None
                        if metadata["currency_hedged"] is None
                        else int(metadata["currency_hedged"])
                    ),
                    metadata["price_basis"],
                    metadata["underlying_index"],
                    metadata["description"],
                ),
            )
            stored_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(market_prices)")
            }
            if "adjusted_close" in stored_columns and "close" not in stored_columns:
                connection.execute("ALTER TABLE market_prices ADD COLUMN close REAL")
                connection.execute(
                    "UPDATE market_prices SET close=adjusted_close WHERE close IS NULL"
                )
                stored_columns.add("close")
            if "adjusted_close" in stored_columns:
                connection.executemany(
                    """INSERT INTO market_prices
                       (symbol, date, close, adjusted_close, volume)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(symbol, date) DO UPDATE SET
                         close=excluded.close,
                         adjusted_close=excluded.adjusted_close,
                         volume=excluded.volume,
                         fetched_at=CURRENT_TIMESTAMP""",
                    [(*row[:3], row[2], row[3]) for row in rows],
                )
            else:
                connection.executemany(
                    """INSERT INTO market_prices
                       (symbol, date, close, volume)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(symbol, date) DO UPDATE SET
                         close=excluded.close,
                         volume=excluded.volume,
                         fetched_at=CURRENT_TIMESTAMP""",
                    rows,
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_market_prices_date "
                "ON market_prices(date)"
            )
            connection.commit()
        return len(rows)

    def catalog(self) -> pd.DataFrame:
        """Return metadata for market series persisted with downloaded data."""
        columns = [
            "series_code",
            "provider_symbol",
            "label",
            "asset_class",
            "instrument_type",
            "exposure_area",
            "region",
            "sector",
            "bond_segment",
            "credit_quality",
            "maturity_band",
            "quote_currency",
            "currency_hedged",
            "price_basis",
            "underlying_index",
            "description",
            "updated_at",
        ]
        if not self._database.is_file():
            return pd.DataFrame(columns=columns)
        with closing(sqlite3.connect(self._database)) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_series'"
            ).fetchone()
            if exists is None:
                return pd.DataFrame(columns=columns)
            rows = connection.execute(
                "SELECT "
                + ", ".join(columns)
                + " FROM market_series ORDER BY asset_class, exposure_area, series_code"
            ).fetchall()
        return pd.DataFrame(rows, columns=columns)
