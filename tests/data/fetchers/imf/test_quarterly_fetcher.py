"""Mocked IMF quarterly SDMX request, parsing, and error cases."""

from __future__ import annotations

import pandas as pd

from macropy.data.fetchers.imf import fetcher_imf_quarterly as imf_quarterly_module
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher


def test_quarterly_fetcher_decodes_sdmx30_and_records_provenance(monkeypatch) -> None:
    payload = {
        "data": {
            "dataSets": [
                {"series": {"0": {"observations": {"0": [100.0], "1": [101.0]}}}}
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

    class Response:
        url = "https://example.invalid/imf/qnea"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(session, provider, url, **kwargs):
        assert session.trust_env is False
        assert provider == "imf"
        assert "/QNEA/+" in url
        assert kwargs["params"] == {"startPeriod": "2024Q1", "endPeriod": "2024Q2"}
        return Response()

    monkeypatch.setattr(imf_quarterly_module, "rate_limited_get", fake_get)
    fetcher = ImfQuarterlyFetcher()

    frame = fetcher.fetch(["NGDP_R"], ["US"], "2024Q1", "2024Q2")

    assert frame["REF_AREA"].tolist() == ["US", "US"]
    assert frame["TIME_PERIOD"].astype(str).tolist() == ["2024Q1", "2024Q2"]
    assert frame["NGDP_R"].tolist() == [100.0, 101.0]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["provider_api_version"] == "3.0"
    assert fetcher.query_provenance[0]["request_key"] == "USA.B1GQ.Q.SA.XDC.Q"


def test_quarterly_fetcher_batches_areas_and_maps_returned_area_dimension(
    monkeypatch,
) -> None:
    payload = {
        "data": {
            "dataSets": [
                {
                    "series": {
                        "0": {"observations": {"0": [100.0]}},
                        "1": {"observations": {"0": [200.0]}},
                    }
                }
            ],
            "structures": [
                {
                    "dimensions": {
                        "series": [
                            {
                                "id": "REF_AREA",
                                "values": [{"id": "USA"}, {"id": "CAN"}],
                            }
                        ],
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"value": "2024-Q1"}],
                            }
                        ],
                    }
                }
            ],
        }
    }

    class Response:
        url = "https://example.invalid/imf/qnea"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    requested_urls = []

    def fake_get(_session, _provider, url, **_kwargs):
        requested_urls.append(url)
        return Response()

    monkeypatch.setattr(imf_quarterly_module, "rate_limited_get", fake_get)
    fetcher = ImfQuarterlyFetcher()

    frame = fetcher.fetch(["NGDP_R"], ["US", "CA"], "2024Q1", "2024Q1")

    assert len(requested_urls) == 1
    assert "USA+CAN.B1GQ.Q.SA.XDC.Q" in requested_urls[0]
    assert frame.set_index("REF_AREA")["NGDP_R"].to_dict() == {
        "US": 100.0,
        "CA": 200.0,
    }
    assert fetcher.query_provenance[0]["areas"] == ["USA", "CAN"]


def test_quarterly_fetcher_decodes_sdmx21_xml_and_retains_series_attributes(
    monkeypatch,
) -> None:
    content = b"""<Root>
      <Series COUNTRY="AUS" SECTOR="S14" FREQ="Q" UNIT="XDC" SCALE="6">
        <Obs TIME_PERIOD="2024-Q1" OBS_VALUE="123.0" OBS_STATUS="A" />
        <Obs TIME_PERIOD="2024-Q2" OBS_VALUE="125.0" OBS_STATUS="P" />
      </Series>
    </Root>"""

    class Response:
        url = "https://example.invalid/imf/fsic"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

    Response.content = content
    monkeypatch.setattr(
        imf_quarterly_module,
        "rate_limited_get",
        lambda *_args, **_kwargs: Response(),
    )
    fetcher = ImfQuarterlyFetcher()

    frame = fetcher.fetch(["IMF_HOUSEHOLD_DEBT_STOCK_XDC"], ["AU"], "2024Q1", "2024Q2")

    assert frame["REF_AREA"].tolist() == ["AU", "AU"]
    assert frame["IMF_HOUSEHOLD_DEBT_STOCK_XDC"].tolist() == [123.0, 125.0]
    provenance = fetcher.query_provenance[0]
    assert provenance["provider_api_version"] == "2.1"
    assert provenance["provider_series_metadata"][0]["attributes"]["SCALE"] == "6"
    assert provenance["provider_series_metadata"][0]["observation_attributes"] == [
        {"OBS_STATUS": "A"},
        {"OBS_STATUS": "P"},
    ]


def test_quarterly_fetcher_records_http_errors_and_returns_empty_panel(
    monkeypatch,
) -> None:
    class FailedResponse:
        url = "https://example.invalid/imf/qnea"

        @staticmethod
        def raise_for_status() -> None:
            raise RuntimeError("simulated HTTP failure")

    monkeypatch.setattr(
        imf_quarterly_module,
        "rate_limited_get",
        lambda *_args, **_kwargs: FailedResponse(),
    )
    fetcher = ImfQuarterlyFetcher()

    frame = fetcher.fetch(["NGDP_R"], ["US"], "2024Q1", "2024Q2")

    assert frame.empty
    assert list(frame.columns) == ["REF_AREA", "TIME_PERIOD", "NGDP_R"]
    assert fetcher.query_errors[0]["error"] == "simulated HTTP failure"
    assert fetcher.query_errors[0]["areas"] == ["USA"]
    assert fetcher.query_provenance == []


def test_quarterly_json_parser_skips_malformed_observations() -> None:
    payload = {
        "data": {
            "dataSets": [
                {
                    "series": {
                        "0": {
                            "observations": {
                                "0": [2.5],
                                "1": [None],
                                "2": ["invalid"],
                                "9": [10.0],
                            }
                        }
                    }
                }
            ],
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {
                                "id": "TIME",
                                "values": [
                                    {"value": "2024-Q1"},
                                    {"value": "2024-Q2"},
                                    {"value": "2024-Q3"},
                                ],
                            }
                        ]
                    }
                }
            ],
        }
    }

    parsed = ImfQuarterlyFetcher._parse_observations(payload)

    assert parsed == [(pd.Period("2024Q1", freq="Q"), 2.5)]
