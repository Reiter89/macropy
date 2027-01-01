from __future__ import annotations

import json

import pandas as pd

from macropy.config.data.config_metadata import INDICATOR_REGISTRY
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetchers.oecd import fetcher_oecd_quarterly as oecd_module
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher
from macropy.data.orchestration.provider_updates import (
    _attach_series_metadata,
    _format_query_error,
)
from macropy.data.storage.series_store import _serialise_provenance_metadata


def test_imf_quarterly_sdmx_structure_maps_quarter_periods() -> None:
    payload = {
        "data": {
            "dataSets": [
                {"series": {"0:0:0:0": {"observations": {"0": [101.5], "1": [103.0]}}}}
            ],
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [
                                    {"value": "2024-Q1"},
                                    {"value": "2024-Q2"},
                                ],
                            }
                        ]
                    }
                }
            ],
        }
    }

    observations = ImfQuarterlyFetcher._parse_observations(payload)

    assert observations == [
        (pd.Period("2024Q1", freq="Q-DEC"), 101.5),
        (pd.Period("2024Q2", freq="Q-DEC"), 103.0),
    ]


def test_oecd_sdmx_structure_and_monthly_quarter_aggregation(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {
                        "id": "MEASURE",
                        "values": [{"id": "TOCAPA"}, {"id": "SHARE"}],
                    },
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [
                            {"id": "2024-01"},
                            {"id": "2024-02"},
                            {"id": "2024-03"},
                            {"id": "2024-04"},
                        ],
                    }
                ],
            }
        },
        "dataSets": [
            {
                "series": {
                    "0:0": {
                        "observations": {
                            "0": [10],
                            "1": [20],
                            "2": [30],
                            "3": [40],
                        }
                    },
                    "0:1": {
                        "observations": {
                            "0": [100],
                            "1": [110],
                            "2": [120],
                            "3": [130],
                        }
                    },
                }
            }
        ],
    }

    class Response:
        status_code = 200
        url = "https://example.invalid/oecd"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def json():
            return payload

    monkeypatch.setattr(
        oecd_module, "rate_limited_get", lambda *args, **kwargs: Response()
    )
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher._fetch_oecd_monthly_indicators(
        areas=["US"],
        flow="TEST_FLOW",
        measures=["TOCAPA", "SHARE"],
        suffix=".TEST",
        start_period="2024Q1",
        end_period="2024Q2",
        output_frequency="Q",
        measure_out={
            "TOCAPA": "OECD_PASSENGER_CAR_REGISTRATIONS_INDEX",
            "SHARE": "SHARE_PRICE_INDEX",
        },
    )

    q1 = frame.loc[frame["TIME_PERIOD"] == pd.Period("2024Q1", freq="Q-DEC")].iloc[0]
    q2 = frame.loc[frame["TIME_PERIOD"] == pd.Period("2024Q2", freq="Q-DEC")].iloc[0]
    assert q1["OECD_PASSENGER_CAR_REGISTRATIONS_INDEX"] == 20
    assert q1["SHARE_PRICE_INDEX"] == 120
    assert q2["OECD_PASSENGER_CAR_REGISTRATIONS_INDEX"] == 40
    assert q2["SHARE_PRICE_INDEX"] == 130


def test_imf_global_commodity_area_is_not_broadcast_to_countries(monkeypatch) -> None:
    fetcher = ImfQuarterlyFetcher()

    def fetch_global(concept, areas, start_period, end_period):
        assert areas == ["US", "DE"]
        return pd.DataFrame(
            {"REF_AREA": ["G001"], "TIME_PERIOD": ["2024Q1"], concept: [88.0]}
        )

    monkeypatch.setattr(fetcher, "_fetch_one", fetch_global)

    frame = fetcher.fetch(["PCOAL"], ["US", "DE"], "2024Q1", "2024Q1")

    assert frame["REF_AREA"].tolist() == ["G001"]


def test_imf_concept_failure_does_not_drop_successful_concepts(monkeypatch) -> None:
    fetcher = ImfQuarterlyFetcher()

    def fetch_one(concept, areas, start_period, end_period):
        if concept == "NGDP":
            raise RuntimeError("simulated QNEA request error")
        return pd.DataFrame(
            {"REF_AREA": ["US"], "TIME_PERIOD": ["2024Q1"], concept: [101.0]}
        )

    monkeypatch.setattr(fetcher, "_fetch_one", fetch_one)

    frame = fetcher.fetch(["NGDP", "PCPI"], ["US"], "2024Q1", "2024Q1")

    assert "NGDP" not in frame
    assert frame.loc[0, "PCPI"] == 101.0
    assert len(fetcher.query_errors) == 1
    assert fetcher.query_errors[0]["concepts"] == ["NGDP"]
    assert "QNEA request error" in fetcher.query_errors[0]["error"]


def test_oecd_dataflow_failure_does_not_drop_other_flow_results(monkeypatch) -> None:
    fetcher = OecdQuarterlyFetcher()

    def failed_rates(areas, start_period, end_period, frequency):
        fetcher._record_query_error(
            flow="DF_FINMARK",
            key="USA.Q.IRLT",
            concepts=["GOV_BOND_YIELD_LT"],
            areas=areas,
            frequency=frequency,
            params={},
            error="simulated rate request error",
        )
        return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "GOV_BOND_YIELD_LT"])

    def successful_cli(*args, **kwargs):
        return pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": [pd.Period("2024Q1", freq="Q")],
                "OECD_CLI": [99.0],
            }
        )

    monkeypatch.setattr(fetcher, "_fetch_oecd_rates", failed_rates)
    monkeypatch.setattr(fetcher, "_fetch_oecd_monthly_indicators", successful_cli)

    frame = fetcher.fetch(
        ["GOV_BOND_YIELD_LT", "OECD_CLI"],
        ["US"],
        start_period="2024Q1",
        end_period="2024Q1",
        frequency="Q",
    )

    assert frame.loc[0, "OECD_CLI"] == 99.0
    assert len(fetcher.query_errors) == 1
    assert "DF_FINMARK" in _format_query_error(fetcher.query_errors[0])


def test_oecd_batched_failure_retries_areas_independently(monkeypatch) -> None:
    fetcher = OecdQuarterlyFetcher()
    requests_seen = []

    class Response:
        status_code = 200
        headers = {}
        url = "https://example.invalid/oecd"

        @staticmethod
        def json():
            return {}

    def fake_get(session, provider, url, **kwargs):
        requests_seen.append(url)
        if "USA+DEU" in url or "USA.M." in url:
            raise RuntimeError("simulated area-specific failure")
        return Response()

    def parse_response(payload, *, measure_out=None):
        return [{"REF_AREA": "DE", "TIME_PERIOD": "2024-01", "REG": 77.0}]

    monkeypatch.setattr(oecd_module, "rate_limited_get", fake_get)
    monkeypatch.setattr(fetcher, "_parse_oecd_response", parse_response)

    frame = fetcher._fetch_oecd_monthly_indicators(
        areas=["US", "DE"],
        flow="TEST_FLOW",
        measures=["TOCAPA"],
        suffix=".TEST",
        start_period="2024Q1",
        end_period="2024Q1",
        output_frequency="Q",
        measure_out={"TOCAPA": "REG"},
    )

    assert any("USA+DEU" in url for url in requests_seen)
    assert any("DEU.M." in url for url in requests_seen)
    assert frame["REF_AREA"].tolist() == ["DE"]
    assert frame.loc[0, "REG"] == 77.0
    assert len(fetcher.query_errors) == 1
    assert fetcher.query_errors[0]["areas"] == ["US"]


def test_quarterly_provider_variants_retain_dimension_and_adjustment_choices() -> None:
    cli = INDICATOR_REGISTRY.select(
        concepts=["OECD_CLI"], frequency="Q", source="OECD"
    )[0]
    cars = INDICATOR_REGISTRY.select(
        concepts=["OECD_PASSENGER_CAR_REGISTRATIONS_INDEX"],
        frequency="Q",
        source="OECD",
    )[0]
    share_prices = INDICATOR_REGISTRY.select(
        concepts=["SHARE_PRICE_INDEX"], frequency="Q", source="OECD"
    )[0]
    imf_sa_gdp = INDICATOR_REGISTRY.select(
        concepts=["NGDP_R"], frequency="Q", source="IMF"
    )[0]
    imf_nsa_gdp = INDICATOR_REGISTRY.select(
        concepts=["NGDP_R_NSA"], frequency="Q", source="IMF"
    )[0]

    assert cli.provider_key_template.endswith(".AA.IX._Z.H")
    assert cli.seasonal_adjustment == "amplitude adjusted (AA)"
    assert cars.native_frequency == "M"
    assert cars.quarterly_aggregation == "mean of monthly index levels"
    assert share_prices.quarterly_aggregation == "last monthly observation in quarter"
    assert imf_sa_gdp.provider_key_template.endswith(".SA.XDC.Q")
    assert imf_nsa_gdp.provider_key_template.endswith(".NSA.XDC.Q")


def test_query_provenance_carries_per_concept_registry_metadata() -> None:
    provenance = [
        {
            "concepts": ["OECD_CLI", "SHARE_PRICE_INDEX"],
            "areas": ["US"],
            "request_key": "USA.M.LI+SHARE.provider-dimensions",
            "frequency": "M",
            "output_frequency": "Q",
            "aggregation": "mean/last",
        }
    ]

    enriched = _attach_series_metadata(
        "oecd", "Q", ["OECD_CLI", "SHARE_PRICE_INDEX"], provenance
    )

    series_metadata = enriched[0]["series_metadata"]
    assert series_metadata["OECD_CLI"]["dataset"].endswith("DF_CLI,4.1")
    assert series_metadata["OECD_CLI"]["provider_key_template"].endswith(".AA.IX._Z.H")
    assert series_metadata["SHARE_PRICE_INDEX"]["quarterly_aggregation"] == (
        "last monthly observation in quarter"
    )
    assert enriched[0]["request_key"] == provenance[0]["request_key"]

    stored = _serialise_provenance_metadata(enriched[0], "SHARE_PRICE_INDEX", "US")
    stored_record = json.loads(stored)
    assert stored_record["concept"] == "SHARE_PRICE_INDEX"
    assert stored_record["area"] == "US"
    assert stored_record["series_metadata"]["quarterly_aggregation"] == (
        "last monthly observation in quarter"
    )
