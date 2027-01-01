"""OECD SDMX quarterly parser behavior."""

from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher


def test_oecd_parser_resolves_dimensions_and_ignores_unmapped_measures() -> None:
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "MEASURE", "values": [{"id": "GDP"}, {"id": "OTHER"}]},
                    {"id": "REF_AREA", "values": [{"id": "DEU"}]},
                ],
                "observation": [{"id": "TIME_PERIOD", "values": [{"id": "2024-Q1"}]}],
            }
        },
        "dataSets": [
            {
                "series": {
                    "0:0": {"observations": {"0": [101.0]}},
                    "1:0": {"observations": {"0": [999.0]}},
                    "invalid:index": {"observations": {"0": [500.0]}},
                }
            }
        ],
    }

    rows = OecdQuarterlyFetcher()._parse_oecd_response(
        payload, measure_out={"GDP": "GDP_REAL"}
    )

    assert rows == [
        {
            "REF_AREA": "DE",
            "TIME_PERIOD": "2024-Q1",
            "GDP_REAL": 101.0,
        }
    ]


def test_oecd_parser_returns_empty_for_missing_dimensions() -> None:
    assert OecdQuarterlyFetcher()._parse_oecd_response({"dataSets": []}) == []


def test_qsa_parser_supports_sdmx_structures_and_skips_invalid_series() -> None:
    payload = {
        "data": {
            "structures": [
                {
                    "dimensions": {
                        "series": [
                            {"id": "REF_AREA", "values": [{"id": "USA"}]},
                            {
                                "id": "TRANSACTION",
                                "values": [{"id": "B8G"}, {"id": "UNMAPPED"}],
                            },
                            {"id": "ACCOUNTING_ENTRY", "values": [{"id": "C"}]},
                        ],
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"id": "2024-Q1"}],
                            }
                        ],
                    }
                }
            ],
            "dataSets": [
                {
                    "series": {
                        "0:0:0": {
                            "observations": {
                                "bad": [1.0],
                                "3": [2.0],
                                "0": [150.0],
                                "1": [],
                            }
                        },
                        "0:1:0": {"observations": {"0": [999.0]}},
                        "bad:key": {"observations": {"0": [888.0]}},
                    }
                }
            ],
        }
    }

    rows = OecdQuarterlyFetcher._parse_oecd_qsa_response(
        payload,
        {
            "B8G:C": "OECD_QSA_HH_NPISH_GROSS_SAVING_XDC",
        },
    )

    assert rows == [
        {
            "REF_AREA": "US",
            "TIME_PERIOD": "2024-Q1",
            "OECD_QSA_HH_NPISH_GROSS_SAVING_XDC": 150.0,
        }
    ]
