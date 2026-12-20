import time
from collections import OrderedDict
from typing import Any, Optional


class TTLCache(OrderedDict):
    """Time-based cache with size limit."""

    def __init__(self, maxsize: int = 1000, ttl: int = 300):
        super().__init__()
        self.maxsize = maxsize
        self.ttl = ttl

    def _is_expired(self, timestamp: float) -> bool:
        """Check if entry is expired."""
        return time.time() - timestamp > self.ttl

    def __getitem__(self, key: Any) -> Any:
        item = super().__getitem__(key)
        if self._is_expired(item[0]):
            del self[key]
            raise KeyError(key)
        return item[1]

    def __setitem__(self, key: Any, value: Any) -> None:
        if len(self) >= self.maxsize:
            self.popitem(last=False)
        super().__setitem__(key, (time.time(), value))

    def get(self, key: Any, default: Optional[Any] = None) -> Any:
        try:
            return self[key]
        except (KeyError, TypeError):
            return default
