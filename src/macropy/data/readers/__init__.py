"""Optional economic series readers."""

from .interfaces import ScraperRequest, ScraperResponse
from .reader import EconomicDataReader

__all__ = ["EconomicDataReader", "ScraperRequest", "ScraperResponse"]
