"""Shared pytest fixtures for the economic test suite."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from ._economic_helpers import (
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
