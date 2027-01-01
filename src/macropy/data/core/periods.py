"""Frequency-aware period parsing for economic datasets."""

from __future__ import annotations

import re
from typing import Iterable, Literal, overload

import pandas as pd

__all__ = ["normalise_frequency", "normalise_period", "normalise_periods"]


def normalise_frequency(frequency: str | None) -> str:
    """Return the canonical ``A``, ``Q``, or ``M`` frequency code."""
    value = (frequency or "A").upper()
    aliases = {"Y": "A", "YE": "A", "ANNUAL": "A", "QUARTERLY": "Q", "MONTHLY": "M"}
    value = aliases.get(value, value)
    if value not in {"A", "Q", "M"}:
        raise ValueError(f"Unsupported frequency '{frequency}'. Expected A, Q, or M.")
    return value


@overload
def normalise_period(
    value: object, frequency: Literal["A", "Y", "YE", "ANNUAL"] = "A"
) -> int: ...


@overload
def normalise_period(
    value: object,
    frequency: Literal["Q", "QUARTERLY", "M", "MONTHLY"],
) -> pd.Period: ...


@overload
def normalise_period(value: object, frequency: str) -> int | pd.Period: ...


def normalise_period(value: object, frequency: str = "A") -> int | pd.Period:
    """Normalize one SDMX period without losing subannual information."""
    frequency = normalise_frequency(frequency)
    if frequency == "A":
        if isinstance(value, pd.Period):
            return int(value.year)
        numeric = pd.to_numeric(str(value), errors="coerce")
        if pd.isna(numeric) or float(numeric) % 1:
            raise ValueError(f"Invalid annual period: {value!r}")
        return int(numeric)

    text = str(value).strip().upper().replace("-", "")
    pattern = r"^\d{4}Q[1-4]$" if frequency == "Q" else r"^\d{4}(0[1-9]|1[0-2])$"
    if not re.fullmatch(pattern, text):
        raise ValueError(f"Invalid {frequency} period: {value!r}")
    try:
        return pd.Period(text, freq=frequency)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {frequency} period: {value!r}") from exc


def normalise_periods(values: Iterable[object], frequency: str = "A") -> pd.Index:
    """Normalize a collection to an integer Index or PeriodIndex."""
    frequency = normalise_frequency(frequency)
    parsed = [normalise_period(value, frequency) for value in values]
    if frequency == "A":
        return pd.Index(parsed, dtype="int64")
    return pd.PeriodIndex(parsed, freq=frequency)
