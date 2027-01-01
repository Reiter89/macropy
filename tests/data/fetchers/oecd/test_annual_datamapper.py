"""Mocked IMF DataMapper supplement tests used by the OECD annual fetcher."""

from __future__ import annotations

from macropy.data.fetchers.oecd import fetcher_oecd_annual as oecd_annual_module
from macropy.data.fetchers.oecd.fetcher_oecd_annual import OecdAnnualFetcher


def test_annual_datamapper_supplement_filters_areas_and_years(monkeypatch) -> None:
    payload = {
        "values": {
            "rltir": {
                "CHN": {"2019": 1.2, "2020": 1.4, "2021": None},
                "USA": {"2020": 2.1},
            }
        }
    }

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return payload

    monkeypatch.setattr(
        oecd_annual_module, "rate_limited_get", lambda *_args, **_kwargs: Response()
    )

    frame = OecdAnnualFetcher()._fetch_datamapper_rltir(
        ["CN"], start_period="2020", end_period="2021"
    )

    assert frame.to_dict(orient="records") == [
        {"REF_AREA": "CN", "TIME_PERIOD": 2020, "REAL_YIELD_LT": 1.4}
    ]
