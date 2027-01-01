"""Fixtures for IMF annual fetcher tests."""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher
from tests.economic._economic_helpers import make_fetcher


@pytest.fixture
def fetcher() -> ImfAnnualFetcher:
    """IMF annual fetcher instance for validation tests."""
    return ImfAnnualFetcher()


@pytest.fixture
def fetcher_with_data() -> tuple[ImfAnnualFetcher, pd.DataFrame]:
    """IMF annual fetcher whose fetch method returns a synthetic panel."""
    return make_fetcher()
