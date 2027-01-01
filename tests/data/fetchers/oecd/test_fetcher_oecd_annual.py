"""OECD annual fetcher contracts."""

from macropy.data.fetchers.oecd.fetcher_oecd_annual import OecdAnnualFetcher


def test_annual_fetcher_exposes_oecd_source_name() -> None:
    assert OecdAnnualFetcher().source_name == "OECD"
