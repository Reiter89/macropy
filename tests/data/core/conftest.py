"""Shared fixtures for data core tests."""

import pytest

from macropy.data import PanelBuilder
from tests.economic._economic_helpers import make_tidy_df


@pytest.fixture
def tidy_df():
    return make_tidy_df()


@pytest.fixture
def panel_df(tidy_df):
    return PanelBuilder().build(tidy_df)
