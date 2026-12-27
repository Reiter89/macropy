"""ETF-oriented investment region membership used by economic suggestions."""

ETF_REGION_MEMBERS: dict[str, tuple[str, ...]] = {
    "north_america": ("US", "CA"),
    "europe_devel": (
        "AT",
        "BE",
        "CH",
        "DE",
        "DK",
        "ES",
        "FI",
        "FR",
        "GB",
        "IE",
        "IT",
        "NL",
        "NO",
        "PT",
        "SE",
    ),
    "japan": ("JP",),
    "asia_pacific_devel": ("AU", "HK", "NZ", "SG"),
    "em_asia": ("CN", "ID", "IN", "KR", "MY", "PH", "TH", "TW"),
    "em_latam": ("AR", "BR", "CL", "CO", "MX", "PE"),
    "em_emea": ("EG", "HU", "PL", "SA", "TR", "ZA"),
}

COUNTRY_TO_ETF_REGION: dict[str, str] = {
    country: region
    for region, countries in ETF_REGION_MEMBERS.items()
    for country in countries
}

__all__ = ["ETF_REGION_MEMBERS", "COUNTRY_TO_ETF_REGION"]
