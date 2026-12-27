"""Knowledge-base subpackage for the cycle suggestion engine.

Contains static lookup maps encoding established economic research on the
relationships between macro cycle phases and asset/sector performance.
No external dependencies.
"""

from macropy.analysis.suggestion.knowledge_base.asset_class_cycle_map import (
    ASSET_CLASS_CYCLE_MAP,
)
from macropy.analysis.suggestion.knowledge_base.geography_cycle_map import (
    GEO_COUNTRY_MAP,
    GEOGRAPHY_CYCLE_MAP,
)
from macropy.analysis.suggestion.knowledge_base.industry_cycle_map import (
    INDUSTRY_CYCLE_MAP,
)
from macropy.analysis.suggestion.knowledge_base.sector_cycle_map import (
    COMMODITY_SECTOR_OVERLAY,
    SECTOR_CYCLE_MAP,
)

__all__ = [
    "SECTOR_CYCLE_MAP",
    "COMMODITY_SECTOR_OVERLAY",
    "ASSET_CLASS_CYCLE_MAP",
    "INDUSTRY_CYCLE_MAP",
    "GEOGRAPHY_CYCLE_MAP",
    "GEO_COUNTRY_MAP",
]
