"""OECD quarterly fetch routing and native QNA parsing tests."""

from __future__ import annotations

import pandas as pd

from macropy.data.fetchers.oecd import fetcher_oecd_quarterly as oecd_quarterly_module
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher


def test_public_quarterly_fetch_routes_and_filters_qna_gdp(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {
                        "id": "TRANSACTION",
                        "values": [{"id": "B1GQ"}, {"id": "P3"}],
                    },
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [
                            {"id": "2024-Q1"},
                            {"id": "2024-Q2"},
                            {"id": "2024-Q3"},
                        ],
                    }
                ],
            }
        },
        "dataSets": [
            {
                "series": {
                    "0:0": {"observations": {"0": [100.0], "1": [101.0], "2": [102.0]}},
                    "0:1": {"observations": {"0": [900.0], "1": [901.0], "2": [902.0]}},
                }
            }
        ],
    }

    class Response:
        url = "https://example.invalid/oecd/qna"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(_session, provider, url, **kwargs):
        assert provider == "oecd"
        assert "DF_QNA" in url
        assert kwargs["params"] == {
            "startPeriod": "2024-Q2",
            "endPeriod": "2024-Q2",
        }
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_QNA_GDP_REAL_SA_XDC"],
        ["US"],
        "2024Q2",
        "2024Q2",
        frequency="Q",
    )

    assert frame["REF_AREA"].tolist() == ["US"]
    assert frame["TIME_PERIOD"].tolist() == [pd.Period("2024Q2", freq="Q-DEC")]
    assert frame["OECD_QNA_GDP_REAL_SA_XDC"].tolist() == [101.0]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["aggregation"] == (
        "native quarterly provider observation"
    )


def test_public_quarterly_fetch_routes_native_kei_series(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {"id": "MEASURE", "values": [{"id": "NODW"}]},
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [{"id": "2024-Q1"}, {"id": "2024-Q2"}],
                    }
                ],
            }
        },
        "dataSets": [{"series": {"0:0": {"observations": {"0": [96.0], "1": [97.0]}}}}],
    }

    class Response:
        status_code = 200
        url = "https://example.invalid/oecd/kei"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def json():
            return payload

    def fake_get(session, provider, url, **kwargs):
        assert session.trust_env is False
        assert provider == "oecd"
        assert "DF_KEI" in url
        assert kwargs["params"] == {
            "startPeriod": "2024-Q1",
            "endPeriod": "2024-Q2",
        }
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_DWELLING_PERMITS_INDEX"],
        ["US"],
        "2024Q1",
        "2024Q2",
        frequency="Q",
    )

    assert frame["REF_AREA"].tolist() == ["US", "US"]
    assert frame["OECD_DWELLING_PERMITS_INDEX"].tolist() == [96.0, 97.0]
    assert fetcher.query_provenance[0]["aggregation"] == (
        "native quarterly provider observation"
    )


def test_public_quarterly_fetch_routes_household_sector_accounts(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {"id": "TRANSACTION", "values": [{"id": "B8G"}]},
                    {"id": "ACCOUNTING_ENTRY", "values": [{"id": "C"}]},
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [{"id": "2024-Q1"}, {"id": "2024-Q2"}],
                    }
                ],
            }
        },
        "dataSets": [
            {"series": {"0:0:0": {"observations": {"0": [150.0], "1": [155.0]}}}}
        ],
    }

    class Response:
        url = "https://example.invalid/oecd/qsa"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(_session, provider, url, **kwargs):
        assert provider == "oecd"
        assert "DF_QSA" in url
        assert kwargs["params"] == {
            "startPeriod": "2024-Q1",
            "endPeriod": "2024-Q2",
        }
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_QSA_HH_NPISH_GROSS_SAVING_XDC"],
        ["US"],
        "2024Q1",
        "2024Q2",
        frequency="Q",
    )

    assert frame["REF_AREA"].tolist() == ["US", "US"]
    assert frame["OECD_QSA_HH_NPISH_GROSS_SAVING_XDC"].tolist() == [150.0, 155.0]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["aggregation"] == "native"


def test_public_quarterly_fetch_routes_productivity_database(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "MEASURE", "values": [{"id": "ULCE"}]},
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                ],
                "observation": [{"id": "TIME_PERIOD", "values": [{"id": "2024-Q1"}]}],
            }
        },
        "dataSets": [{"series": {"0:0": {"observations": {"0": [104.5]}}}}],
    }

    class Response:
        url = "https://example.invalid/oecd/pdb"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(session, provider, url, **kwargs):
        assert session.trust_env is False
        assert provider == "oecd"
        assert "DF_PDB_ULC_Q" in url
        assert kwargs["params"] == {
            "startPeriod": "2024-Q1",
            "endPeriod": "2024-Q1",
        }
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_UNIT_LABOUR_COST_INDEX"],
        ["US"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame["REF_AREA"].tolist() == ["US"]
    assert frame["OECD_UNIT_LABOUR_COST_INDEX"].tolist() == [104.5]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["aggregation"] == "native"


def test_public_quarterly_fetch_routes_house_price_indicators(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "MEASURE", "values": [{"id": "RHP"}]},
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                ],
                "observation": [{"id": "TIME_PERIOD", "values": [{"id": "2024-Q1"}]}],
            }
        },
        "dataSets": [{"series": {"0:0": {"observations": {"0": [128.0]}}}}],
    }

    class Response:
        url = "https://example.invalid/oecd/ahpi"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(_session, provider, url, **kwargs):
        assert provider == "oecd"
        assert "DF_HOUSE_PRICES" in url
        assert kwargs["params"] == {
            "startPeriod": "2024-Q1",
            "endPeriod": "2024-Q1",
        }
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_HOUSE_PRICE_REAL"],
        ["US"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame["REF_AREA"].tolist() == ["US"]
    assert frame["OECD_HOUSE_PRICE_REAL"].tolist() == [128.0]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["aggregation"] == "native"


def test_public_quarterly_fetch_routes_hourly_earnings(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {"id": "MEASURE", "values": [{"id": "EAR"}]},
                ],
                "observation": [{"id": "TIME_PERIOD", "values": [{"id": "2024-Q1"}]}],
            }
        },
        "dataSets": [{"series": {"0:0": {"observations": {"0": [112.25]}}}}],
    }

    class Response:
        url = "https://example.invalid/oecd/hourly-earnings"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json():
            return payload

    def fake_get(_session, provider, url, **kwargs):
        assert provider == "oecd"
        assert "DF_HOU_EAR" in url
        assert kwargs["params"] == {
            "startPeriod": "2024-Q1",
            "endPeriod": "2024-Q1",
        }
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_HOURLY_EARNINGS_MANUFACTURING"],
        ["US"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame["REF_AREA"].tolist() == ["US"]
    assert frame["OECD_HOURLY_EARNINGS_MANUFACTURING"].tolist() == [112.25]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["aggregation"] == "native"


def test_qsa_batch_failure_returns_per_area_retry_results(monkeypatch) -> None:
    fallback = pd.DataFrame(
        {
            "REF_AREA": ["US"],
            "TIME_PERIOD": [pd.Period("2024Q1", freq="Q-DEC")],
            "OECD_QSA_HH_NPISH_GROSS_SAVING_XDC": [150.0],
        }
    )
    fetcher = OecdQuarterlyFetcher()
    retry_args = []

    def fail_request(*_args, **_kwargs):
        raise RuntimeError("batch unavailable")

    def retry_each_area(method, areas, *args, **kwargs):
        retry_args.append((method, areas, args, kwargs))
        return fallback

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fail_request)
    monkeypatch.setattr(fetcher, "_retry_each_area", retry_each_area)

    frame = fetcher.fetch(
        ["OECD_QSA_HH_NPISH_GROSS_SAVING_XDC"],
        ["US", "DE"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame.equals(fallback)
    assert len(retry_args) == 1
    assert retry_args[0][1] == ["US", "DE"]
    assert fetcher.query_errors == []


def test_public_quarterly_fetch_aggregates_cli_months_to_quarter(monkeypatch) -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "MEASURE", "values": [{"id": "LI"}]},
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [
                            {"id": "2024-01"},
                            {"id": "2024-02"},
                            {"id": "2024-03"},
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
                            "0": [90.0],
                            "1": [99.0],
                            "2": [102.0],
                        }
                    }
                }
            }
        ],
    }

    class Response:
        status_code = 200
        url = "https://example.invalid/oecd/cli"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        @staticmethod
        def json():
            return payload

    def fake_get(session, provider, url, **kwargs):
        assert session.trust_env is False
        assert provider == "oecd"
        assert "DF_CLI" in url
        assert ".M.LI" in url
        assert kwargs["params"]["lastNObservations"].isdigit()
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(["OECD_CLI"], ["US"], "2024Q1", "2024Q1", frequency="Q")

    assert frame["REF_AREA"].tolist() == ["US"]
    assert frame["OECD_CLI"].tolist() == [97.0]
    assert fetcher.query_errors == []
    assert fetcher.query_provenance[0]["aggregation"] == "mean"
    assert fetcher.query_provenance[0]["frequency"] == "M"
    assert fetcher.query_provenance[0]["output_frequency"] == "Q"


def test_quarterly_kei_http_error_is_recorded(monkeypatch) -> None:
    class Response:
        status_code = 503
        url = "https://example.invalid/oecd/kei"
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

    def fake_get(_session, provider, url, **_kwargs):
        assert provider == "oecd"
        assert "DF_KEI" in url
        return Response()

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_DWELLING_PERMITS_INDEX"],
        ["US"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame.empty
    assert len(fetcher.query_errors) == 1
    assert fetcher.query_errors[0]["error"] == "HTTP 503"
    assert fetcher.query_errors[0]["dataset"].endswith("DF_KEI,4.0")


def test_pdb_request_chunks_more_than_eight_areas(monkeypatch) -> None:
    calls = []

    class Response:
        headers = {"Date": "Mon, 01 Jan 2024 00:00:00 GMT"}

        def __init__(self, area: str) -> None:
            self.url = f"https://example.invalid/oecd/pdb/{area}"
            self.area = area

        @staticmethod
        def raise_for_status() -> None:
            return None

        def json(self):
            return {
                "structure": {
                    "dimensions": {
                        "series": [
                            {"id": "MEASURE", "values": [{"id": "ULCE"}]},
                            {"id": "REF_AREA", "values": [{"id": self.area}]},
                        ],
                        "observation": [
                            {"id": "TIME_PERIOD", "values": [{"id": "2024-Q1"}]}
                        ],
                    }
                },
                "dataSets": [{"series": {"0:0": {"observations": {"0": [100.0]}}}}],
            }

    def fake_get(_session, provider, url, **_kwargs):
        assert provider == "oecd"
        key = url.rsplit("/", 1)[-1]
        areas = key.split(".Q.", 1)[0].split("+")
        calls.append(areas)
        return Response(areas[0])

    monkeypatch.setattr(oecd_quarterly_module, "rate_limited_get", fake_get)
    fetcher = OecdQuarterlyFetcher()
    areas = ["US", "CA", "MX", "GB", "DE", "FR", "IT", "JP", "AU"]

    frame = fetcher.fetch(
        ["OECD_UNIT_LABOUR_COST_INDEX"],
        areas,
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert [len(chunk) for chunk in calls] == [8, 1]
    assert frame["REF_AREA"].tolist() == ["AU", "US"]
    assert frame["OECD_UNIT_LABOUR_COST_INDEX"].tolist() == [100.0, 100.0]


def test_qna_request_failure_is_recorded_without_retry_for_one_area(
    monkeypatch,
) -> None:
    class Response:
        url = "https://example.invalid/oecd/qna"

        @staticmethod
        def raise_for_status() -> None:
            raise RuntimeError("QNA unavailable")

    monkeypatch.setattr(
        oecd_quarterly_module,
        "rate_limited_get",
        lambda *_args, **_kwargs: Response(),
    )
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_QNA_GDP_REAL_SA_XDC"],
        ["US"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame.empty
    assert len(fetcher.query_errors) == 1
    assert fetcher.query_errors[0]["areas"] == ["US"]
    assert "QNA unavailable" in fetcher.query_errors[0]["error"]


def test_qsa_request_failure_is_recorded_without_retry_for_one_area(
    monkeypatch,
) -> None:
    class Response:
        url = "https://example.invalid/oecd/qsa"

        @staticmethod
        def raise_for_status() -> None:
            raise RuntimeError("QSA unavailable")

    monkeypatch.setattr(
        oecd_quarterly_module,
        "rate_limited_get",
        lambda *_args, **_kwargs: Response(),
    )
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(
        ["OECD_QSA_HH_NPISH_GROSS_SAVING_XDC"],
        ["US"],
        "2024Q1",
        "2024Q1",
        frequency="Q",
    )

    assert frame.empty
    assert len(fetcher.query_errors) == 1
    assert fetcher.query_errors[0]["areas"] == ["US"]
    assert "QSA unavailable" in fetcher.query_errors[0]["error"]


def test_cli_http_error_is_recorded_without_retry_for_one_area(monkeypatch) -> None:
    class Response:
        status_code = 429
        url = "https://example.invalid/oecd/cli"

    monkeypatch.setattr(
        oecd_quarterly_module,
        "rate_limited_get",
        lambda *_args, **_kwargs: Response(),
    )
    fetcher = OecdQuarterlyFetcher()

    frame = fetcher.fetch(["OECD_CLI"], ["US"], "2024Q1", "2024Q1", frequency="Q")

    assert frame.empty
    assert len(fetcher.query_errors) == 1
    assert fetcher.query_errors[0]["error"] == "HTTP 429"
    assert fetcher.query_errors[0]["dataset"].endswith("DF_CLI,4.1")
