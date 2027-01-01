"""BIS fetcher composition tests with source-specific fetcher doubles."""

from __future__ import annotations

import pandas as pd

from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.fetchers.bis.fetcher_bis import (
    BisFetcher,
    _aggregate_monthly_to_quarterly,
    _parse_bis_sdmx_to_periods,
)


class StaticBisSubFetcher(BaseFetcher):
    def __init__(self, source_name: str, value: float) -> None:
        self._source_name = source_name
        self._value = value

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch(
        self,
        concepts,
        ref_areas=None,
        start_period=None,
        end_period=None,
        *,
        frequency=None,
    ):
        concept = concepts[0]
        frame = pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": [2020], concept: [self._value]}
        )
        self.validate_output(frame, frequency=frequency)
        return frame


def test_bis_fetcher_merges_source_specific_results() -> None:
    fetcher = BisFetcher()
    fetcher._sub_fetchers = {
        "BIS_POLICY_RATE": StaticBisSubFetcher("BIS_POLICY_RATE", 1.0),
        "BIS_CREDIT": StaticBisSubFetcher("BIS_CREDIT", 2.0),
    }

    frame = fetcher.fetch(
        concepts=["CB_POLICY_RATE", "CREDIT_TO_GDP"],
        ref_areas=["US"],
        start_period="2020",
        end_period="2020",
    )

    assert fetcher.source_name == "BIS"
    assert frame.loc[0, "CB_POLICY_RATE"] == 1.0
    assert frame.loc[0, "CREDIT_TO_GDP"] == 2.0


def test_bis_sdmx_parser_finds_area_dimension_and_skips_missing_values() -> None:
    payload = {
        "data": {
            "structures": [
                {
                    "dimensions": {
                        "series": [
                            {"id": "FREQ", "values": [{"id": "Q"}]},
                            {"id": "REF_AREA", "values": [{"id": "US"}, {"id": "DE"}]},
                        ],
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"id": "2024-Q1"}, {"id": "2024-Q2"}],
                            }
                        ],
                    }
                }
            ],
            "dataSets": [
                {
                    "series": {
                        "0:0": {"observations": {"0": [4.0], "1": [None]}},
                        "0:1": {"observations": {"0": [2.0], "1": [3.0]}},
                        "invalid:index": {"observations": {"0": [50.0]}},
                        "0:2": {"observations": {"0": [60.0]}},
                    }
                }
            ],
        }
    }

    parsed = _parse_bis_sdmx_to_periods(payload, log_label="BIS test")

    assert parsed == {"US": {"2024-Q1": 4.0}, "DE": {"2024-Q1": 2.0, "2024-Q2": 3.0}}


def test_bis_sdmx_parser_returns_empty_for_missing_structure() -> None:
    assert _parse_bis_sdmx_to_periods({}, log_label="BIS test") == {}


def test_bis_monthly_aggregation_supports_mean_and_quarter_end_value() -> None:
    monthly = {
        "US": {
            "2024-01": 10.0,
            "2024-02": 20.0,
            "2024-03": 30.0,
            "2024-04": 40.0,
        }
    }

    mean = _aggregate_monthly_to_quarterly(monthly, "MEAN_INDEX")
    last = _aggregate_monthly_to_quarterly(monthly, "LAST_INDEX", method="last")

    assert mean["MEAN_INDEX"].tolist() == [20.0, 40.0]
    assert last["LAST_INDEX"].tolist() == [30.0, 40.0]
