"""OECD annual and quarterly data adapters."""

from macropy.data.fetchers.oecd.fetcher_oecd_annual import OecdAnnualFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher

__all__ = ["OecdAnnualFetcher", "OecdQuarterlyFetcher"]
