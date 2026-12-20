"""Shared pytest fixtures for the economic test suite."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from macropy.data import ImfAnnualFetcher

from ._economic_helpers import (
    make_fetcher,
    make_mock_client,
)


@pytest.fixture
def mock_client() -> MagicMock:
    """Generic mock pre-configured with default IMF-like responses."""
    client, _ = make_mock_client()
    return client


@pytest.fixture
def expected_df() -> pd.DataFrame:
    """Expected tidy DataFrame matching the default mock client output."""
    _, df = make_mock_client()
    return df


@pytest.fixture
def fetcher() -> ImfAnnualFetcher:
    """ImfAnnualFetcher instance (no HTTP calls — fetch() is mocked per test)."""
    return ImfAnnualFetcher()


@pytest.fixture
def fetcher_with_data() -> tuple[ImfAnnualFetcher, pd.DataFrame]:
    """ImfAnnualFetcher whose fetch() returns a pre-built DataFrame directly."""
    return make_fetcher()
