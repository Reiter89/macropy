"""Streamlit selectors for configured country groups and countries."""

from __future__ import annotations

import streamlit as st

from macropy.config.data.config_groups import COUNTRY_GROUPS, COUNTRY_NAMES

_PREFERRED_GROUPS = (
    "G7",
    "EUROPE",
    "EUR_ALL",
    "EU_27",
    "NORTH_AMERICA",
    "ASIA_PACIFIC",
    "EAST_ASIA",
    "SOUTH_ASIA",
    "OCEANIA",
    "ASEAN5",
    "G20",
    "BRICS",
    "ADVANCED",
    "EMERGING",
)
_GROUP_LABELS = {
    "EUR_ALL": "Euro area",
    "EU_27": "European Union (EU-27)",
    "NORTH_AMERICA": "North America",
    "ASIA_PACIFIC": "Asia Pacific",
    "EAST_ASIA": "East Asia",
    "SOUTH_ASIA": "South Asia",
    "OCEANIA": "Oceania",
    "ASEAN5": "ASEAN-5",
    "ASEAN10": "ASEAN-10",
    "LATAM": "Latin America",
    "LATAM_MAJOR": "Major Latin American economies",
    "EUROPE": "Europe",
    "EUR_CORE": "Euro area core",
    "EUR_PERIPHERY": "Euro area periphery",
    "ADVANCED": "Advanced economies",
    "EMERGING": "Emerging economies",
    "FRONTIER": "Frontier markets",
    "WORLD": "World coverage",
}


def group_options() -> tuple[str, ...]:
    """Return common configured groups first, then remaining groups."""
    preferred = [group for group in _PREFERRED_GROUPS if group in COUNTRY_GROUPS]
    remaining = sorted(set(COUNTRY_GROUPS).difference(preferred))
    return (*preferred, *remaining)


def group_label(group: str) -> str:
    """Return a readable group label with its configured country count."""
    name = _GROUP_LABELS.get(group, group.replace("_", " ").title())
    return f"{name} ({len(COUNTRY_GROUPS[group])} countries)"


def country_label(code: str) -> str:
    """Return a country name with its ISO code for unambiguous selection."""
    return f"{COUNTRY_NAMES.get(code, code)} ({code})"


def group_selectbox(label: str, *, default: str, key: str) -> str:
    """Render a configured country-group selector and return its group key."""
    options = group_options()
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, format_func=group_label, key=key)


def country_selectbox(label: str, *, group: str, default: str, key: str) -> str:
    """Render a named-country selector limited to a configured group's members."""
    options = tuple(COUNTRY_GROUPS[group])
    selected = default if default in options else options[0]
    return st.selectbox(
        label,
        options,
        index=options.index(selected),
        format_func=country_label,
        key=key,
    )


def country_multiselect(
    label: str, *, default: tuple[str, ...], key: str
) -> tuple[str, ...]:
    """Render a multi-country selector with readable labels and code values."""
    all_codes = set(COUNTRY_NAMES).union(
        code for members in COUNTRY_GROUPS.values() for code in members
    )
    options = tuple(sorted(all_codes, key=lambda code: COUNTRY_NAMES.get(code, code)))
    selected = tuple(code for code in default if code in options)
    return tuple(
        st.multiselect(
            label,
            options,
            default=selected,
            format_func=country_label,
            key=key,
        )
    )
