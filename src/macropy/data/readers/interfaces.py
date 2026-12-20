"""
Scraper interfaces and abstract base classes.

This module defines the common interfaces that all scrapers must implement,
ensuring consistency and interoperability across different data sources.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import pandas as pd


@dataclass
class ScraperRequest:
    """Base request object for all scrapers."""

    symbol: str
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    interval: str = "1d"
    extra_params: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.extra_params is None:
            self.extra_params = {}


@dataclass
class ScraperResponse:
    """Standardized response object from all scrapers."""

    success: bool
    data: Optional[Union[pd.DataFrame, Dict[str, Any]]] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    source: Optional[str] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ICacheable(ABC):
    """
    Interface for scrapers that support caching.
    """

    @abstractmethod
    def clear_cache(self) -> None:
        """Clear all cached data."""

    @abstractmethod
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""


class IRateLimited(ABC):
    """
    Interface for scrapers that implement rate limiting.
    """

    @abstractmethod
    def set_rate_limit(self, requests_per_second: float) -> None:
        """Set the rate limit for requests."""

    @abstractmethod
    def get_rate_limit_status(self) -> Dict[str, Any]:
        """Get current rate limiting status."""
