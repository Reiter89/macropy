"""Map Yahoo Finance daily history to MacroPy's market-price contract."""

from __future__ import annotations

import pandas as pd

__all__ = ["map_yahoo_market_prices"]


def map_yahoo_market_prices(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Return symbol/date/close/volume rows from Yahoo history."""
    columns = ["symbol", "date", "close", "volume"]
    if raw.empty:
        return pd.DataFrame(columns=columns)
    if "Close" not in raw.columns:
        raise ValueError("Yahoo Finance response has no Close column.")
    dates = pd.DatetimeIndex(raw.index).date
    frame = pd.DataFrame(
        {
            "symbol": symbol.strip().upper(),
            "date": [item.isoformat() for item in dates],
            "close": pd.to_numeric(raw["Close"], errors="coerce").to_numpy(),
            "volume": (
                pd.to_numeric(raw["Volume"], errors="coerce").to_numpy()
                if "Volume" in raw
                else 0
            ),
        }
    )
    frame = frame.dropna(subset=["close"])
    frame["volume"] = (
        pd.to_numeric(frame["volume"], errors="coerce").fillna(0).astype("int64")
    )
    return (
        frame.drop_duplicates(["symbol", "date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
