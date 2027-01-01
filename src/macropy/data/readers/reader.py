"""
Pandas DataReader-based scraper implementation.

This module provides a scraper that uses pandas-datareader to access
economic sources including FRED, OECD, Eurostat and World Bank.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import pandas_datareader.data as web  # type: ignore[import-untyped]
from pandas_datareader import get_data_fred  # type: ignore[import-untyped]

from .base import BaseDataScraper
from .interfaces import ScraperRequest, ScraperResponse


class EconomicDataReader(BaseDataScraper):
    """
    Data scraper using pandas-datareader library.

    This scraper provides access to multiple data sources:
    - FRED (Federal Reserve Economic Data)
    - OECD, Eurostat, World Bank and Bank of Canada
    - Other supported pandas-datareader sources
    """

    # Mapping of data sources to their pandas-datareader functions
    DATA_SOURCES = {
        "fred": get_data_fred,
    }

    def __init__(
        self, data_source: str = "fred", config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize PandasDataReader scraper.

        Args:
            data_source: Primary data source ("fred", "oecd", "eurostat", "worldbank", "bankofcanada")
            config: Optional configuration overrides
        """
        super().__init__(f"pandas_datareader_{data_source}", config)

        self.data_source = data_source.lower()
        if self.data_source not in self.list_available_sources():
            raise ValueError("Unsupported economic data source")
        self._default_start_delta = (
            self._config.get("SUPPORTED_APIS", {})
            .get("pandas_datareader", {})
            .get("default_start_date_delta_days", 30)
        )

        # Retry configuration
        self._retry_count = (
            self._config.get("SUPPORTED_APIS", {})
            .get("pandas_datareader", {})
            .get("reader_params", {})
            .get("retry_count", 3)
        )
        self._retry_pause = (
            self._config.get("SUPPORTED_APIS", {})
            .get("pandas_datareader", {})
            .get("reader_params", {})
            .get("pause", 0.1)
        )

    def _get_data_function(self, source: Optional[str] = None):
        """
        Get the appropriate pandas-datareader function for a data source.

        Args:
            source: Data source name (defaults to self.data_source)

        Returns:
            Function to call for data retrieval
        """
        source = source or self.data_source
        if source in self.DATA_SOURCES:
            return self.DATA_SOURCES[source]

        # Fallback to generic web.DataReader
        return lambda symbol, start, end, **kwargs: web.DataReader(
            symbol, source, start, end, **kwargs
        )

    def get_historical_data(self, request: ScraperRequest) -> ScraperResponse:
        """
        Fetch historical data using pandas-datareader.

        Args:
            request: ScraperRequest with symbol and date range

        Returns:
            ScraperResponse with historical data as DataFrame
        """
        if not self._validate_symbol(request.symbol):
            return self._handle_error(ValueError(f"Invalid symbol: {request.symbol}"))

        # Set default date range if not provided
        end_date = request.end_date or datetime.now()
        start_date = request.start_date or (
            end_date - timedelta(days=self._default_start_delta)
        )

        if not self._validate_date_range(start_date, end_date):
            return self._handle_error(ValueError("Invalid date range"))

        # Check cache first
        cache_key = self._get_cache_key(
            "historical",
            symbol=request.symbol,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            source=self.data_source,
        )

        if cached_result := self._cache.get(cache_key):
            return cached_result

        try:
            self._enforce_rate_limit()

            data_function = self._get_data_function()

            # Prepare parameters
            params = {
                "start": start_date,
                "end": end_date,
                "retry_count": self._retry_count,
                "pause": self._retry_pause,
            }

            # Add extra parameters from request
            if request.extra_params:
                params.update(request.extra_params)

            # Fetch data with retry logic
            data = None
            last_error = None

            for attempt in range(self._retry_count):
                try:
                    if self.data_source in ["fred"]:
                        # FRED doesn't need start/end parameters in the same way
                        data = data_function(request.symbol, start_date, end_date)
                    else:
                        data = data_function(request.symbol, **params)
                    break
                except Exception as e:
                    last_error = e
                    if attempt < self._retry_count - 1:
                        import time

                        time.sleep(self._retry_pause * (attempt + 1))
                    continue

            if data is None or (isinstance(data, pd.DataFrame) and data.empty):
                error_msg = f"No data found for symbol {request.symbol}"
                if last_error:
                    error_msg += f" (Last error: {last_error})"
                return self._handle_error(ValueError(error_msg))

            # Standardize column names if it's a DataFrame
            if isinstance(data, pd.DataFrame):
                data.columns = [col.lower().replace(" ", "_") for col in data.columns]

            response = self._create_success_response(
                data=data,
                metadata={
                    "symbol": request.symbol,
                    "data_source": self.data_source,
                    "rows": len(data) if isinstance(data, pd.DataFrame) else 1,
                    "date_range": {
                        "start": start_date.isoformat(),
                        "end": end_date.isoformat(),
                    },
                },
            )

            # Cache the result
            self._cache[cache_key] = response
            return response

        except Exception as e:
            return self._handle_error(e, "get_historical_data")

    def get_fred_data(
        self,
        series_id: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> ScraperResponse:
        """
        Get FRED economic data by series ID.

        This method is specific to FRED data source.

        Args:
            series_id: FRED series identifier (e.g., "GDP", "UNRATE")
            start_date: Start date for data
            end_date: End date for data

        Returns:
            ScraperResponse with FRED data
        """
        if self.data_source != "fred":
            return self._handle_error(
                ValueError("get_fred_data() only available for FRED data source")
            )

        request = ScraperRequest(
            symbol=series_id, start_date=start_date, end_date=end_date
        )

        return self.get_historical_data(request)

    def get_supported_symbols(self, limit: int = 100) -> List[str]:
        """
        Get a list of supported symbols for the current data source.

        Note: This is a placeholder - actual implementation would depend on the specific data source.

        Args:
            limit: Maximum number of symbols to return

        Returns:
            List of supported symbols
        """
        # This would need to be implemented per data source
        # For now, return empty list as this varies greatly by source
        self._logger.warning(
            f"get_supported_symbols not implemented for {self.data_source}"
        )
        return []

    @staticmethod
    def list_available_sources():
        return ["fred", "bankofcanada", "eurostat", "oecd", "worldbank"]

    @property
    def supported_intervals(self):
        return ["1d", "1w", "1m", "1q", "1y"]
