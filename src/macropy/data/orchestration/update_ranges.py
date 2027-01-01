"""Plan provider requests from stored observations and checked intervals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping

import pandas as pd

__all__ = ["ProviderUpdateRange", "plan_provider_update_ranges"]

RECENT_OVERLAP_PERIODS = 4
NO_DATA_RECHECK_DAYS = 30


@dataclass(frozen=True)
class ProviderUpdateRange:
    """One bounded or latest-ended request for compatible series and areas."""

    start_period: str
    end_period: str | None
    concepts: tuple[str, ...]
    areas: tuple[str, ...]


def plan_provider_update_ranges(
    *,
    frequency: str,
    start_period: str,
    end_period: str | None = None,
    concepts: Iterable[str],
    areas: Iterable[str],
    observations: Mapping[tuple[str, str], Iterable[str]],
    checked_intervals: Mapping[tuple[str, str], Iterable[tuple[str, str, str]]],
    now: datetime | None = None,
    overlap_periods: int = RECENT_OVERLAP_PERIODS,
    no_data_recheck_after: timedelta = timedelta(days=NO_DATA_RECHECK_DAYS),
) -> list[ProviderUpdateRange]:
    """Return only unchecked gaps, plus a small revision window at the tail.

    Successful queries that returned no values are supplied through
    ``checked_intervals``. Their recent edge is rechecked after
    ``no_data_recheck_after`` so a provider can later publish new observations.
    """
    normalized_frequency = frequency.upper()
    period_frequency = "Y-DEC" if normalized_frequency == "A" else "Q-DEC"
    floor = pd.Period(start_period, freq=period_frequency)
    current = pd.Period(now or datetime.now(timezone.utc), freq=period_frequency)
    if current < floor:
        current = floor
    if end_period is not None:
        requested_end = pd.Period(end_period, freq=period_frequency)
        current = min(current, requested_end)
    current_ordinal = current.ordinal
    interval_pairs: dict[tuple[int, int | None], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    recheck_cutoff = (now or datetime.now(timezone.utc)) - no_data_recheck_after

    for concept in dict.fromkeys(str(value) for value in concepts):
        for area in dict.fromkeys(str(value) for value in areas):
            pair = (concept, area)
            all_observed = [
                pd.Period(value, freq=period_frequency).ordinal
                for value in observations.get(pair, ())
            ]
            all_observed = [value for value in all_observed if value >= floor.ordinal]
            observed = [value for value in all_observed if value <= current_ordinal]
            checked = list(checked_intervals.get(pair, ()))
            covered_intervals = [(value, value) for value in observed]
            for checked_start, checked_end, _checked_at in checked:
                lower = max(
                    floor.ordinal,
                    pd.Period(checked_start, freq=period_frequency).ordinal,
                )
                upper = min(
                    current_ordinal,
                    pd.Period(checked_end, freq=period_frequency).ordinal,
                )
                if lower <= upper:
                    covered_intervals.append((lower, upper))

            missing = _subtract_covered(
                floor.ordinal, current_ordinal, covered_intervals
            )
            pair_intervals: list[tuple[int, int | None]] = [
                (start, end) for start, end in missing
            ]

            latest_observation = max(all_observed, default=None)
            if latest_observation is not None:
                overlap_start = max(
                    floor.ordinal, current_ordinal - overlap_periods + 1
                )
                pair_intervals.append((overlap_start, None))
            elif checked:
                latest_check = max(
                    datetime.fromisoformat(checked_at)
                    for _start, _end, checked_at in checked
                )
                if latest_check < recheck_cutoff:
                    recent_start = max(
                        floor.ordinal, current_ordinal - overlap_periods + 1
                    )
                    pair_intervals.append((recent_start, None))

            for interval_start, interval_end in _merge_open_intervals(pair_intervals):
                interval_pairs[(interval_start, interval_end)][concept].add(area)

    ranges = []
    for (start, end), concept_areas in interval_pairs.items():
        area_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for concept, selected_areas in concept_areas.items():
            area_groups[tuple(sorted(selected_areas))].append(concept)
        for area_tuple, selected_concepts in area_groups.items():
            ranges.append(
                ProviderUpdateRange(
                    start_period=str(pd.Period(ordinal=start, freq=period_frequency)),
                    end_period=str(
                        pd.Period(
                            ordinal=(
                                current_ordinal
                                if end is None
                                else min(end, current_ordinal)
                            ),
                            freq=period_frequency,
                        )
                    ),
                    concepts=tuple(sorted(selected_concepts)),
                    areas=area_tuple,
                )
            )
    return sorted(
        ranges,
        key=lambda item: (
            item.start_period,
            item.end_period or "9999",
            item.areas,
            item.concepts,
        ),
    )


def _subtract_covered(
    lower: int, upper: int, intervals: Iterable[tuple[int, int]]
) -> list[tuple[int, int]]:
    merged = _merge_closed_intervals(intervals)
    missing = []
    cursor = lower
    for start, end in merged:
        if end < cursor:
            continue
        if start > cursor:
            missing.append((cursor, min(start - 1, upper)))
        cursor = max(cursor, end + 1)
        if cursor > upper:
            break
    if cursor <= upper:
        missing.append((cursor, upper))
    return missing


def _merge_closed_intervals(
    intervals: Iterable[tuple[int, int]],
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _merge_open_intervals(
    intervals: Iterable[tuple[int, int | None]],
) -> list[tuple[int, int | None]]:
    merged: list[tuple[int, int | None]] = []
    for start, end in sorted(intervals, key=lambda item: item[0]):
        if not merged:
            merged.append((start, end))
            continue
        previous_start, previous_end = merged[-1]
        if previous_end is None or start <= previous_end + 1:
            merged[-1] = (
                previous_start,
                None if previous_end is None or end is None else max(previous_end, end),
            )
        else:
            merged.append((start, end))
    return merged
