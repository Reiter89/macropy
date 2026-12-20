"""
Base scraper implementation with common functionality.

This module provides a base implementation that handles common concerns
like caching, rate limiting, error handling, and configuration management.
"""

import logging
import time
from abc import ABC
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .cache import TTLCache
from .config import (
    SCRAPER_ANALYSIS_CONFIG,
    SCRAPER_CACHE_CONFIG,
    SCRAPER_CATEGORIES,
    SCRAPER_COLUMNS_CONFIG,
    SCRAPER_HEALTH_CONFIG,
)
from .interfaces import (
    ICacheable,
    IRateLimited,
    ScraperResponse,
)


def get_default_scraper_config() -> Dict[str, Any]:
    """Get default scraper configuration using harmonized structure."""
    return {
        "CACHE": SCRAPER_CACHE_CONFIG,
        "HEALTH": SCRAPER_HEALTH_CONFIG,
        "ANALYSIS": SCRAPER_ANALYSIS_CONFIG,
        "CATEGORIES": SCRAPER_CATEGORIES,
        "COLUMNS": SCRAPER_COLUMNS_CONFIG,
    }


class BaseDataScraper(ICacheable, IRateLimited, ABC):
    """
    Base implementation for data scrapers providing common functionality.

    This class implements common patterns like caching, rate limiting,
    error handling, and configuration management that most scrapers need.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize base scraper.

        Args:
            name: Unique identifier for this scraper
            config: Optional configuration overrides
        """
        self._name = name
        self._config = config or get_default_scraper_config()
        self._logger = logging.getLogger(f"macropy.data.readers.{name}")

        # Initialize cache
        cache_config = self._config.get("CACHE", {})
        self._cache = TTLCache(
            maxsize=cache_config.get("MAXSIZE", 1000), ttl=cache_config.get("TTL", 300)
        )

        # Initialize rate limiter
        self._rate_limit = self._config.get("RATE_LIMIT", {}).get(
            "REQUESTS_PER_SECOND", 10.0
        )
        self._last_request_time = 0.0
        self._request_count = 0

        # Track initialization time for stats
        self._created_at = datetime.now()

    @property
    def name(self) -> str:
        """Get the name identifier of this scraper."""
        return self._name

    def _enforce_rate_limit(self) -> None:
        """Enforce rate limiting between requests."""
        if self._rate_limit <= 0:
            return

        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        min_interval = 1.0 / self._rate_limit

        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            time.sleep(sleep_time)

        self._last_request_time = time.time()
        self._request_count += 1

    def _get_cache_key(self, method: str, **kwargs) -> str:
        """Generate a cache key for the given method and parameters."""
        # Sort kwargs for consistent key generation
        sorted_params = sorted(kwargs.items())
        param_str = "_".join(f"{k}:{v}" for k, v in sorted_params)
        return f"{self._name}:{method}:{param_str}"

    def _handle_error(self, error: Exception, context: str = "") -> ScraperResponse:
        """
        Handle errors in a standardized way.

        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred

        Returns:
            ScraperResponse with error information
        """
        error_msg = f"{context}: {str(error)}" if context else str(error)
        self._logger.error(f"Error in {self._name}: {error_msg}")

        return ScraperResponse(
            success=False,
            error=error_msg,
            source=self._name,
            metadata={"error_type": type(error).__name__},
        )

    def _create_success_response(
        self,
        data: Union[pd.DataFrame, Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ScraperResponse:
        """
        Create a successful response.

        Args:
            data: The scraped data
            metadata: Additional metadata

        Returns:
            ScraperResponse with success=True
        """
        return ScraperResponse(
            success=True, data=data, source=self._name, metadata=metadata or {}
        )

    def _validate_symbol(self, symbol: str) -> bool:
        """
        Validate a trading symbol.

        Args:
            symbol: Symbol to validate

        Returns:
            True if valid, False otherwise
        """
        if not isinstance(symbol, str) or not symbol.strip():
            return False

        # Basic validation - can be overridden by specific scrapers
        return len(symbol) <= 10 and symbol.replace(".", "").replace("-", "").isalnum()

    def _validate_date_range(
        self, start_date: Optional[datetime], end_date: Optional[datetime]
    ) -> bool:
        """
        Validate date range parameters.

        Args:
            start_date: Start date
            end_date: End date

        Returns:
            True if valid, False otherwise
        """
        if start_date and end_date:
            if start_date > end_date:
                return False

            # Check if date range is reasonable (not too far in the future)
            now = datetime.now()
            if start_date > now + timedelta(days=1) or end_date > now + timedelta(
                days=1
            ):
                return False

        return True

    # ICacheable implementation
    def clear_cache(self) -> None:
        """Clear all cached data."""
        self._cache.clear()
        self._logger.info(f"Cache cleared for {self._name}")

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cache_size": len(self._cache),
            "max_size": self._cache.maxsize,
            "ttl": self._cache.ttl,
            "hits": getattr(self._cache, "hits", 0),
            "misses": getattr(self._cache, "misses", 0),
        }

    # IRateLimited implementation
    def set_rate_limit(self, requests_per_second: float) -> None:
        """Set the rate limit for requests."""
        self._rate_limit = max(0.0, requests_per_second)
        self._logger.info(f"Rate limit set to {self._rate_limit} requests/second")

    def get_rate_limit_status(self) -> Dict[str, Any]:
        """Get current rate limiting status."""
        return {
            "requests_per_second": self._rate_limit,
            "total_requests": self._request_count,
            "last_request_time": self._last_request_time,
            "created_at": self._created_at.isoformat(),
        }

    def is_available(self) -> bool:
        """
        Base implementation - check if scraper is available.

        Subclasses should override this to perform specific availability checks.
        """
        return True

    @property
    def supported_intervals(self) -> List[str]:
        """
        Base supported intervals - can be overridden by subclasses.
        """
        return ["1d", "1h", "1m"]
