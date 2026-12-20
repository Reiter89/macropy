"""Preserved economic-reader defaults."""

SCRAPER_CATEGORIES = {
    "supported_apis": ["yahoo", "pandas_datareader"],
    "endpoints": {
        "yahoo": [
            "history",
            "dividends",
            "splits",
            "info",
            "recommendations",
            "calendar",
            "earnings",
            "quarterly_earnings",
            "financials",
            "quarterly_financials",
            "balance_sheet",
            "quarterly_balance_sheet",
            "cashflow",
            "quarterly_cashflow",
            "sustainability",
            "major_holders",
            "institutional_holders",
            "options",
        ],
        "pandas_datareader": ["history", "dividends", "splits"],
    },
}

SCRAPER_COLUMNS_CONFIG = {
    "default_history_period": "1mo",
    "default_interval": "1d",
    "unified_default_date_delta": 30,
    "yahoo_params": {
        "period": "1mo",
        "interval": "1d",
        "prepost": False,
        "actions": True,
        "auto_adjust": False,
        "back_adjust": False,
        "rounding": False,
        "tz": None,
    },
    "pandas_datareader_params": {
        "default_start_date_delta_days": 30,
        "default_backend_for_pandasdatareader": "stooq",
    },
}

SCRAPER_ANALYSIS_CONFIG = {
    # IMPORTANT: Preserving original API and rate limiting values
    "api_settings": {
        "yahoo": {
            "endpoints": [
                "history",
                "dividends",
                "splits",
                "info",
                "recommendations",
                "calendar",
                "earnings",
                "quarterly_earnings",
                "financials",
                "quarterly_financials",
                "balance_sheet",
                "quarterly_balance_sheet",
                "cashflow",
                "quarterly_cashflow",
                "sustainability",
                "major_holders",
                "institutional_holders",
                "options",
            ],
            "history_params": {
                "period": "1mo",
                "interval": "1d",
                "prepost": False,
                "actions": True,
                "auto_adjust": False,
                "back_adjust": False,
                "rounding": False,
                "tz": None,
            },
        },
        "pandas_datareader": {
            "endpoints": ["history", "dividends", "splits"],
            "reader_params": {
                "retry_count": 3,
                "pause": 0.001,  # PRESERVED: Original API timing
            },
            "default_start_date_delta_days": 30,
            "default_backend_for_pandasdatareader": "stooq",
        },
    }
}

SCRAPER_HEALTH_CONFIG = {
    # IMPORTANT: Preserving original rate limiting values
    "rate_limit": {"requests_per_second": 10.0},  # PRESERVED: Original rate limit
    "http_settings": {
        "retries": 3,  # PRESERVED: Original retry count
        "timeout": 30,  # PRESERVED: Original timeout
    },
    "connection_health": {
        "max_failures": 5,
        "backoff_factor": 2.0,
        "health_check_interval": 300,
    },
}

SCRAPER_CACHE_CONFIG = {
    # IMPORTANT: Preserving original cache values
    "ttl": 300,  # PRESERVED: Original cache TTL in seconds
    "maxsize": 1000,  # PRESERVED: Original max cache size
    "strategy": "LRU",
    "persistent_cache": False,
    "cache_compression": False,
}
