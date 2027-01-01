"""Country-group and indicator helpers for the IMF economic package.

These utilities are designed to be called from notebooks and scripts to:

* Resolve any group specification (alias, group name, list, or
  comma-separated string) to a list of REF_AREA country codes.
* Browse available country groups and IMF indicators interactively.

Typical notebook usage
----------------------
>>> from macropy import resolve_areas, list_groups, list_indicators
>>>
>>> # Browse what's available
>>> list_groups()
>>> list_indicators("fiscal")
>>>
>>> # Use in config
>>> FOCUS_GROUP   = "G7"          # named group
>>> COMPARE_GROUP = "EM"          # alias for EMERGING
>>> CUSTOM        = "US,DE,FR,JP" # comma-separated codes
>>> OTHER         = ["BR", "IN", "CN"]  # explicit list
>>>
>>> areas = resolve_areas(FOCUS_GROUP)   # → ["US", "GB", "DE", ...]
"""

from __future__ import annotations

from typing import List, Union

import pandas as pd

from macropy.config.data.config_groups import (
    COUNTRY_GROUPS,
    COUNTRY_NAMES,
    GROUP_ALIASES,
    PROVIDER_AGGREGATE_NAMES,
    PROVIDER_AGGREGATE_PROVIDERS,
)
from macropy.config.data.config_metadata import INDICATOR_REGISTRY
from macropy.config.data.config_sources import source_configs
from macropy.config.data.fetchers.imf.config_imf_annual import (
    IMF_ALL_INDICATORS,
    IMF_INDICATOR_CATEGORIES,
)

__all__ = [
    "resolve_areas",
    "resolve_labeled_areas",
    "list_groups",
    "list_indicators",
    "country_catalog",
    "area_catalog",
    "indicator_catalog",
    "source_catalog",
]


def source_catalog(frequency: str | None = None) -> pd.DataFrame:
    """Describe source coverage and default concepts by workflow frequency."""
    frequencies = [frequency] if frequency is not None else ["A", "Q"]
    rows = []
    for selected_frequency in frequencies:
        for source, config in source_configs(selected_frequency).items():
            concepts = config.concepts_for(selected_frequency)
            rows.append(
                {
                    "frequency": str(selected_frequency).upper()[0],
                    "source": source,
                    "dataset": config.dataset_id,
                    "native_frequency": config.native_frequency,
                    "default_concepts": ", ".join(concepts),
                    "concept_count": len(concepts),
                }
            )
    return pd.DataFrame(rows)


def country_catalog(group: Union[str, List[str], None] = None) -> pd.DataFrame:
    """Return selectable country codes, names, and configured memberships."""
    selected = set(resolve_areas(group)) if group is not None else None
    codes = list(COUNTRY_NAMES)
    if selected is not None:
        codes = [code for code in codes if code in selected]
        codes.extend(sorted(selected.difference(codes)))
    return pd.DataFrame(
        [
            {
                "code": code,
                "country": COUNTRY_NAMES.get(code, code),
                "groups": ", ".join(
                    name for name, members in COUNTRY_GROUPS.items() if code in members
                ),
            }
            for code in codes
        ]
    )


def area_catalog(spec: Union[str, List[str], None] = None) -> pd.DataFrame:
    """Return country and provider-aggregate areas with their area type.

    Country groups remain country-only. Pass an explicit list such as
    ``["EU"]`` to select the provider's European Union aggregate; the plain
    string ``"EU"`` continues to resolve to MacroPy's configured EU country
    group.
    """
    selected = set(resolve_areas(spec)) if spec is not None else None
    rows = []
    for code, name in COUNTRY_NAMES.items():
        if selected is None or code in selected:
            rows.append(
                {
                    "code": code,
                    "area": name,
                    "area_type": "country",
                    "provider": "",
                    "groups": ", ".join(
                        group
                        for group, members in COUNTRY_GROUPS.items()
                        if code in members
                    ),
                }
            )
    for code, name in PROVIDER_AGGREGATE_NAMES.items():
        if selected is None or code in selected:
            rows.append(
                {
                    "code": code,
                    "area": name,
                    "area_type": "provider_aggregate",
                    "provider": PROVIDER_AGGREGATE_PROVIDERS[code],
                    "groups": "",
                }
            )
    return pd.DataFrame(
        rows, columns=["code", "area", "area_type", "provider", "groups"]
    )


def indicator_catalog(
    frequency: str = "A",
    concepts: List[str] | None = None,
    category: str | None = None,
) -> pd.DataFrame:
    """Describe indicators supported by the annual or quarterly pipeline.

    The annual catalog contains IMF WEO and annualized BIS/OECD series. The
    quarterly catalog contains IMF topical dataflows and native BIS/OECD
    financial conditions. It is generated from the fetcher configuration.
    """
    table = INDICATOR_REGISTRY.table(
        frequency=frequency, concepts=concepts, category=category
    )
    if table.empty:
        return table
    frequency_code = "Q" if str(frequency).upper().startswith("Q") else "A"
    table = table.assign(
        frequency=frequency_code,
        source=lambda frame: frame.apply(
            lambda row: (
                f"IMF {row['dataset']}" if row["source"] == "IMF" else row["source"]
            ),
            axis=1,
        ),
        unit_or_kind=lambda frame: frame["unit"].where(
            frame["unit"].ne(""), frame["kind"]
        ),
        default=lambda frame: frame[
            "default_quarterly" if frequency_code == "Q" else "default_annual"
        ],
    )
    # Preserve the compact notebook-facing schema while retaining richer
    # registry columns after it.
    leading = [
        "code",
        "label",
        "category",
        "frequency",
        "source",
        "dataset",
        "unit_or_kind",
        "description",
        "default",
    ]
    return table[leading + [column for column in table if column not in leading]]


def resolve_areas(spec: Union[str, List[str]]) -> List[str]:
    """Resolve any group specification to a deduplicated list of REF_AREA codes.

    Parameters
    ----------
    spec:
        One of the following forms:

        * **Named group** — ``"G7"``, ``"BRICS"``, ``"EUR_ALL"``, ``"ADVANCED"``
        * **Short alias** — ``"NA"`` (North America), ``"EU"`` (Europe),
          ``"EM"`` (Emerging Markets), ``"DM"`` (Advanced), ``"SEA"``
          (Southeast Asia), ``"LAC"`` (Latin America), ``"MEAST"``
          (Middle East), ``"AFRICA"`` (Sub-Saharan Africa)
        * **Single country code** — ``"US"``, ``"DE"``
        * **Comma-separated custom area list** — ``"US,DE,FR,JP"``
        * **List of codes** — ``["US", "DE", "FR"]``

    Returns
    -------
    list of str
        Deduplicated REF_AREA codes in the order they appear.

    Raises
    ------
    TypeError
        If *spec* is not a str or list.

    Notes
    -----
    When resolving a plain string:

    1. If it contains a comma → split and treat each part as a country code.
    2. Normalise to upper-case.
    3. Check ``GROUP_ALIASES`` first.
    4. Check ``COUNTRY_GROUPS``.
    5. Fall back to treating it as a single country code.

    To force a literal country code that happens to match an alias (e.g.
    Namibia ``"NA"``), wrap it in a list: ``resolve_areas(["NA"])``. Use
    the same form for provider aggregates, such as ``resolve_areas(["EU"])``;
    plain ``"EU"`` continues to expand the configured EU country group.

    Custom named groups can be added to ``COUNTRY_GROUPS``. Area-level
    coverage is independent: a selected group does not require every provider
    series to exist for every member.
    """
    if isinstance(spec, (list, tuple)):
        return list(dict.fromkeys(str(c).strip().upper() for c in spec))

    if isinstance(spec, str):
        # Comma-separated list: "US,DE,FR"
        if "," in spec:
            return list(dict.fromkeys(c.strip().upper() for c in spec.split(",")))

        upper = spec.strip().upper()

        # Resolve alias → canonical group name
        if upper in GROUP_ALIASES:
            upper = GROUP_ALIASES[upper]

        # Look up named group
        if upper in COUNTRY_GROUPS:
            return list(COUNTRY_GROUPS[upper])

        # Single country code
        return [upper]

    raise TypeError(f"resolve_areas: expected str or list, got {type(spec).__name__!r}")


def resolve_labeled_areas(
    spec: List[Union[str, List[str]]],
) -> dict:
    """Resolve a mixed list of group names and country codes to a labeled dict.

    Returns a ``{label: [country_codes]}`` mapping that can be passed directly
    as the *country_groups* argument to
    :meth:`~macropy.analysis.transformation.FeatureMatrixPreparer.build`.

    Parameters
    ----------
    spec:
        Ordered list where each element is one of:

        * **Group key or alias** — ``"G7"``, ``"ADVANCED"``, ``"EM"`` … →
          expands to its member countries; label = canonical group name.
        * **Single country code** — ``"DE"``, ``"US"`` … →
          becomes its own label/class.
        * **List of country codes** — ``["US", "CA"]`` →
          each code becomes its own label/class.

    Priority rules
    --------------
    1. **Single country codes always win over group membership.** A country
       listed explicitly (as a bare string or inside a list) is excluded from
       every group that also contains it, regardless of spec order.
    2. **Within groups, first-mentioned assignment wins.** If two groups share
       a country, the group listed earlier in *spec* keeps it.

    Examples
    --------
    >>> resolve_labeled_areas(["EUR_CORE", "DE"])
    {'EUR_CORE': ['FR', 'NL', 'BE', 'AT', 'FI'], 'DE': ['DE']}

    >>> resolve_labeled_areas(["G7", "ADVANCED"])
    # G7 countries → "G7"; remaining advanced economies → "ADVANCED"

    >>> resolve_labeled_areas(["US", "DE", "FR", "ADVANCED"])
    # US, DE, FR as individual classes; ADVANCED minus those three → "ADVANCED"

    >>> resolve_labeled_areas(["G7", "BRICS", "FRONTIER"])
    # Three group labels; each country in exactly one class (first-wins)
    """
    # ---- first pass: categorise items --------------------------------
    # Items are stored as (label, [codes], is_group)
    items: List[tuple] = []
    # Single-country codes have highest priority — collect them first.
    reserved: set = set()

    for item in spec:
        if isinstance(item, (list, tuple)):
            for c in item:
                code = str(c).strip().upper()
                items.append((code, [code], False))
                reserved.add(code)
        else:
            upper = str(item).strip().upper()
            canonical = GROUP_ALIASES.get(upper, upper)
            if canonical in COUNTRY_GROUPS:
                items.append((canonical, list(COUNTRY_GROUPS[canonical]), True))
            else:
                items.append((upper, [upper], False))
                reserved.add(upper)

    # ---- second pass: assign countries -------------------------------
    result: dict = {}
    group_assigned: set = set()  # tracks inter-group first-wins

    for label, codes, is_group in items:
        if is_group:
            available = [
                c for c in codes if c not in reserved and c not in group_assigned
            ]
            if available:
                result[label] = available
                group_assigned.update(available)
        else:
            result[label] = codes

    return result


def list_groups() -> pd.DataFrame:
    """Return a DataFrame of all available country groups.

    Columns: ``group``, ``alias``, ``n_countries``, ``countries``

    Use this to discover valid values for ``FOCUS_GROUP`` / ``COMPARE_GROUP``
    in the analysis notebook.

    Examples
    --------
    >>> list_groups()
    >>> list_groups().query("n_countries <= 10")
    """
    alias_inv: dict[str, str] = {}
    for alias, group in GROUP_ALIASES.items():
        # Only keep the shortest alias per group
        if group not in alias_inv or len(alias) < len(alias_inv[group]):
            alias_inv[group] = alias

    rows = []
    for name, codes in COUNTRY_GROUPS.items():
        labels = [COUNTRY_NAMES.get(c, c) for c in codes]
        rows.append(
            {
                "group": name,
                "alias": alias_inv.get(name, ""),
                "n_countries": len(codes),
                "countries": ", ".join(labels),
            }
        )

    return pd.DataFrame(rows)


def list_indicators(category: str | None = None) -> pd.DataFrame:
    """Return a DataFrame of IMF indicator codes and human-readable labels.

    Parameters
    ----------
    category:
        Filter to a single indicator category (``"output"``, ``"prices"``,
        ``"fiscal"``, ``"labour"``, ``"external"``, ``"trade"``, etc.).
        Pass ``"?"`` to print all available categories.
        When ``None`` (default) all indicators are returned.

    Returns
    -------
    pd.DataFrame
        Columns: ``code``, ``label``, ``category``

    Examples
    --------
    >>> list_indicators()                  # all indicators
    >>> list_indicators("fiscal")          # only fiscal indicators
    >>> list_indicators("?")               # print available categories
    """
    available = sorted(IMF_INDICATOR_CATEGORIES.keys())

    if category == "?":
        print("Available categories:", ", ".join(available))
        return pd.DataFrame(columns=["code", "label", "category"])

    if category is not None and category not in IMF_INDICATOR_CATEGORIES:
        raise KeyError(f"Unknown category '{category}'. " f"Choose from: {available}")

    # Build code → category lookup
    code_to_cat: dict[str, str] = {}
    for cat, codes in IMF_INDICATOR_CATEGORIES.items():
        for c in codes:
            code_to_cat[c] = cat

    rows = []
    for code, label in IMF_ALL_INDICATORS.items():
        cat = code_to_cat.get(code, "")
        if category is None or cat == category:
            rows.append({"code": code, "label": label, "category": cat})

    return pd.DataFrame(rows)
