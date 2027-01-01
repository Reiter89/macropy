"""Mocked IMF annual SDMX response tests."""

from __future__ import annotations

from macropy.data.fetchers.imf import fetcher_imf_annual as imf_annual_module
from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher


def test_annual_fetcher_sends_requested_start_period_to_imf(monkeypatch) -> None:
    payload = {
        "data": {
            "dataSets": [
                {"series": {"0:0": {"observations": {"0": [1.0], "1": [2.0]}}}}
            ],
            "structures": [
                {
                    "dimensions": {
                        "series": [
                            {"id": "REF_AREA", "values": [{"id": "USA"}]},
                            {"id": "INDICATOR", "values": [{"id": "NGDP_RPCH"}]},
                        ],
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"value": "1900"}, {"value": "1980"}],
                            }
                        ],
                    }
                }
            ],
        }
    }
    requests: list[dict[str, object]] = []

    class Response:
        url = "https://example.invalid/imf/weo"
        headers = {"Content-Type": "application/json"}
        text = ""

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(_session, _provider, _url, **kwargs):
        requests.append(kwargs)
        return Response()

    monkeypatch.setattr(imf_annual_module, "rate_limited_get", fake_get)

    frame = ImfAnnualFetcher().fetch(
        concepts=["NGDP_RPCH"],
        ref_areas=["US"],
        start_period="1900",
        end_period="1980",
    )

    assert requests[0]["params"] == {"startPeriod": "1900", "endPeriod": "1980"}
    assert frame["TIME_PERIOD"].tolist() == [1900, 1980]


def test_annual_fetcher_decodes_sdmx_dimensions_and_observations(monkeypatch) -> None:
    payload = {
        "data": {
            "dataSets": [
                {"series": {"0:0": {"observations": {"0": [2.5], "1": [3.0]}}}}
            ],
            "structures": [
                {
                    "dimensions": {
                        "series": [
                            {"id": "REF_AREA", "values": [{"id": "USA"}]},
                            {"id": "INDICATOR", "values": [{"id": "NGDP_RPCH"}]},
                        ],
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"value": "2020"}, {"value": "2021"}],
                            }
                        ],
                    }
                }
            ],
        }
    }

    class Response:
        url = "https://example.invalid/imf/weo"
        headers = {"Content-Type": "application/json"}
        text = ""

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(*_args, **_kwargs):
        return Response()

    monkeypatch.setattr(imf_annual_module, "rate_limited_get", fake_get)

    fetcher = ImfAnnualFetcher()
    frame = fetcher.fetch(
        concepts=["NGDP_RPCH"],
        ref_areas=["US"],
        start_period="2020",
        end_period="2021",
        frequency="A",
    )

    assert frame["REF_AREA"].tolist() == ["US", "US"]
    assert frame["TIME_PERIOD"].tolist() == [2020, 2021]
    assert frame["NGDP_RPCH"].tolist() == [2.5, 3.0]
    assert frame["is_forecast"].tolist() == [False, False]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["status"] == "success"
    assert fetcher.query_provenance[0]["concepts"] == ["NGDP_RPCH"]
    assert fetcher.query_provenance[0]["areas"] == ["US"]


def test_annual_fetcher_records_valid_empty_batch_as_no_data(monkeypatch) -> None:
    payload = {
        "data": {
            "dataSets": [],
            "structures": [
                {
                    "dimensions": {
                        "series": [],
                        "observation": [{"id": "TIME_PERIOD", "values": []}],
                    }
                }
            ],
        }
    }

    class Response:
        url = "https://example.invalid/imf/weo"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}
        text = ""

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    monkeypatch.setattr(
        imf_annual_module, "rate_limited_get", lambda *_args, **_kwargs: Response()
    )
    fetcher = ImfAnnualFetcher()

    frame = fetcher.fetch(["NGDP_RPCH"], ["US"], "2020", "2024")

    assert frame.empty
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["status"] == "no_data"
