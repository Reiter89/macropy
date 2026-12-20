"""Shared fixtures and helpers for economic/data tests."""

import pandas as pd
import pytest

from macropy.data import PanelBuilder


def make_tidy_df(
    countries=("US", "DE"),
    years=(2010, 2011, 2012),
    concepts=("NGDP_RPCH", "PCPIPCH"),
) -> pd.DataFrame:
    """Return a minimal tidy (long) DataFrame suitable for PanelBuilder."""
    rows = []
    for country in countries:
        for year in years:
            for concept in concepts:
                rows.append(
                    {
                        "REF_AREA": country,
                        "TIME_PERIOD": year,
                        "CONCEPT": concept,
                        "value": float(len(rows) + 1),
                        "concept_label": concept,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture
def tidy_df():
    return make_tidy_df()


@pytest.fixture
def panel_df(tidy_df):
    return PanelBuilder().build(tidy_df)
