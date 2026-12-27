"""Canonical schema and precision shared by economic data workflows."""

AREA_COL = "REF_AREA"
TIME_COL = "TIME_PERIOD"
CONCEPT_COL = "CONCEPT"
VALUE_COL = "value"
DECIMAL_PLACES = 2
MIN_PERIODS_FOR_TREND = 3

PANEL_SCHEMA = {
    "decimal_places": DECIMAL_PLACES,
    "min_periods_for_trend": MIN_PERIODS_FOR_TREND,
    "time_col": TIME_COL,
    "area_col": AREA_COL,
    "concept_col": CONCEPT_COL,
    "value_col": VALUE_COL,
}

__all__ = [
    "AREA_COL",
    "TIME_COL",
    "CONCEPT_COL",
    "VALUE_COL",
    "DECIMAL_PLACES",
    "MIN_PERIODS_FOR_TREND",
    "PANEL_SCHEMA",
]
