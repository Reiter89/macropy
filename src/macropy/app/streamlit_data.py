"""Streamlit UI for explicit provider updates and indicator databases."""

from __future__ import annotations

import sqlite3
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from macropy.app.area_selectors import group_selectbox
from macropy.app.backups import (
    create_backup,
    install_indicator_database,
    list_backups,
    restore_backup,
    validate_database,
)
from macropy.app.database_migration import (
    is_legacy_panel_database,
    migrate_legacy_panel_database,
)
from macropy.config.data.config_group_helpers import resolve_areas
from macropy.config.data.fetchers.yahoo.config_yahoo_market import MARKET_SERIES
from macropy.data.catalog import series_for, source_name
from macropy.data.core.aggregation import aggregate_daily_market_prices
from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.fetchers.yahoo.fetcher_yahoo_market import YahooMarketFetcher
from macropy.data.orchestration.market_updates import (
    MarketUpdateResult,
    update_market_series,
)
from macropy.data.orchestration.provider_updates import (
    update_all_providers,
    update_provider,
)
from macropy.data.storage.market_cache import MarketPriceCache
from macropy.data.storage.market_store import MarketPriceStore
from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache

__all__ = ["render_data_tab"]


@st.cache_resource
def _market_fetcher(cache_dir: Path) -> YahooMarketFetcher:
    """Keep the bounded in-memory benchmark response cache across reruns."""
    return YahooMarketFetcher(cache_dir=cache_dir)


def _update_status_frame(results: list[object]) -> pd.DataFrame:
    """Build a concise status table without dumping large concept tuples."""
    rows = []
    for result in results:
        rows.append(
            {
                "provider": getattr(result, "provider", "").upper(),
                "frequency": getattr(result, "frequency", ""),
                "status": getattr(result, "state", "").replace("_", " ").title(),
                "rows stored": getattr(result, "rows", 0),
                "cache reused": getattr(result, "cache_hit", False),
                "concepts requested": len(getattr(result, "requested_concepts", ())),
                "concepts with data somewhere": len(
                    getattr(result, "returned_concepts", ())
                ),
                "concepts with no data anywhere": len(
                    getattr(result, "missing_concepts", ())
                ),
                "details": getattr(result, "message", ""),
            }
        )
    return pd.DataFrame(rows)


def _missing_concept_frame(results: list[object]) -> pd.DataFrame:
    """List requested concepts with no observations in any selected area."""
    rows = []
    for result in results:
        for concept in getattr(result, "missing_concepts", ()):
            rows.append(
                {
                    "provider": getattr(result, "provider", ""),
                    "frequency": getattr(result, "frequency", ""),
                    "concept": concept,
                }
            )
    return pd.DataFrame(rows, columns=["provider", "frequency", "concept"])


def _coverage_summary(coverage: pd.DataFrame) -> pd.DataFrame:
    """Summarize stored rows by provider concept and frequency."""
    if coverage.empty:
        return coverage
    return (
        coverage.groupby(
            ["source_name", "frequency", "concept"], as_index=False, dropna=False
        )
        .agg(
            areas_covered=("ref_area", "nunique"),
            first_period=("first_period", "min"),
            last_period=("last_period", "max"),
            observations=("observations", "sum"),
        )
        .sort_values(["frequency", "concept"])
    )


def _indicator_glossary_frame() -> pd.DataFrame:
    """Show indicators configured in provider fetchers, independent of UI picks."""
    rows = []
    for provider in ("imf", "oecd", "bis"):
        for frequency in ("A", "Q"):
            for spec in series_for(provider, frequency):
                rows.append(
                    {
                        "provider": spec.source,
                        "database": source_name(provider, frequency),
                        "frequency": "Annual" if frequency == "A" else "Quarterly",
                        "indicator": spec.code,
                        "label": spec.label,
                        "canonical concept": spec.canonical_concept or spec.code,
                        "dataset": spec.dataset,
                        "provider key template": spec.provider_key_template,
                        "provider concept / selector": spec.provider_concept,
                        "series role": spec.series_role,
                        "unit": spec.unit,
                        "price basis": spec.price_basis,
                        "adjustment": spec.seasonal_adjustment,
                        "provider transformation": spec.provider_transformation,
                        "quarterly aggregation": spec.quarterly_aggregation,
                        "annual aggregation": spec.annual_aggregation,
                        "default": (
                            spec.is_default_annual
                            if frequency == "A"
                            else spec.is_default_quarterly
                        ),
                        "description": spec.description,
                        "provider status": (
                            "Paused" if provider == "bis" else "Available"
                        ),
                    }
                )
    return pd.DataFrame(rows)


def render_data_tab(cache: ProviderPanelCache, paths: dict[str, Path]) -> None:
    st.subheader("Provider data and indicator databases")
    st.caption(f"Indicator databases: `{paths['databases']}`")
    st.caption(f"Persistent provider-response cache: `{paths['provider_cache']}`")
    st.write(
        "Update provider series here. Matching fresh responses come from the "
        "separate persistent cache. Analysis reads the stored indicator series."
    )
    st.subheader("Update settings")
    group = group_selectbox("Country group", default="WORLD", key="data_group")
    annual_start = st.text_input("Annual start year", "1900", key="data_annual_start")
    quarterly_start_year, quarterly_start_quarter = st.columns(2)
    quarter_year = quarterly_start_year.text_input(
        "Quarterly start year", "1900", key="data_quarterly_start_year"
    )
    quarter = quarterly_start_quarter.selectbox(
        "Quarterly start quarter",
        ("Q1", "Q2", "Q3", "Q4"),
        index=0,
        key="data_quarterly_start_quarter",
    )
    quarterly_start = f"{quarter_year}{quarter}"
    annual_indicator_set = st.selectbox(
        "Annual provider indicator set",
        ("all", "default"),
        index=0,
        key="data_annual_indicators",
    )
    imf_quarterly_specs = series_for("imf", "Q")
    oecd_quarterly_specs = series_for("oecd", "Q")
    quarterly_indicator_set = st.selectbox(
        "Quarterly IMF indicator set",
        ("all", "default", "custom"),
        index=0,
        key="data_quarterly_indicators",
    )
    quarterly_oecd_indicator_set = st.selectbox(
        "Quarterly OECD indicator set",
        ("all", "default", "custom"),
        index=0,
        key="data_quarterly_oecd_indicators",
    )
    imf_quarterly_selection: str | tuple[str, ...] = quarterly_indicator_set
    if quarterly_indicator_set == "custom":
        imf_quarterly_selection = tuple(
            st.multiselect(
                "IMF quarterly concepts",
                [spec.code for spec in imf_quarterly_specs],
                default=[
                    spec.code
                    for spec in imf_quarterly_specs
                    if spec.is_default_quarterly
                ],
                key="data_quarterly_imf_concepts",
            )
        )
    oecd_quarterly_selection: str | tuple[str, ...] = quarterly_oecd_indicator_set
    if quarterly_oecd_indicator_set == "custom":
        oecd_quarterly_selection = tuple(
            st.multiselect(
                "OECD quarterly concepts",
                [spec.code for spec in oecd_quarterly_specs],
                default=[
                    spec.code
                    for spec in oecd_quarterly_specs
                    if spec.is_default_quarterly
                ],
                key="data_quarterly_oecd_concepts",
            )
        )
    try:
        annual_request = AnnualDataRequest(
            groups=group,
            indicators=annual_indicator_set,
            start=annual_start,
            use_source_cache=True,
        )
        quarterly_request = QuarterlyDataRequest(
            groups=group,
            indicators=imf_quarterly_selection,
            oecd_indicators=oecd_quarterly_selection,
            start=quarterly_start,
            use_source_cache=True,
        )
    except (TypeError, ValueError) as error:
        st.error(f"Check the provider update request: {error}")
        annual_request = quarterly_request = None
    request_signature = (
        group,
        annual_start,
        quarterly_start,
        annual_indicator_set,
        str(imf_quarterly_selection),
        str(oecd_quarterly_selection),
    )

    series = ProviderIndicatorStore(paths["home"])
    progress_line = st.empty()

    def show_update_progress(message: str) -> None:
        progress_line.caption(f"⏳ {message}")

    def selected_concepts(provider: str, frequency: str) -> list[str]:
        """Resolve the currently selected provider concepts for a frequency."""
        specs = series_for(provider, frequency)
        if frequency == "A":
            selection: str | tuple[str, ...] = annual_indicator_set
            default_flag = "is_default_annual"
        elif provider == "imf":
            selection = imf_quarterly_selection
            default_flag = "is_default_quarterly"
        elif provider == "oecd":
            selection = oecd_quarterly_selection
            default_flag = "is_default_quarterly"
        else:
            selection = "all"
            default_flag = "is_default_quarterly"
        if selection == "all":
            return [spec.code for spec in specs]
        if selection == "default":
            return [spec.code for spec in specs if getattr(spec, default_flag)]
        return list(selection)

    def clear_provider_coverage(provider: str) -> None:
        """Forget selected annual and quarterly coverage for one provider."""
        areas = resolve_areas(group)
        for frequency in ("A", "Q"):
            concepts: list[str] | None = selected_concepts(provider, frequency)
            if provider == "bis" and frequency == "Q":
                concepts = None
            cache.clear_coverage_checks(
                source_name(provider, frequency),
                frequency,
                concepts=concepts,
                ref_areas=areas,
            )

    def recheck_provider_database(provider: str) -> None:
        """Refetch selected annual and quarterly history for one provider."""
        provider_label = provider.upper()
        with st.spinner(f"Rechecking selected {provider_label} history…"):
            clear_provider_coverage(provider)
            results = update_provider(
                provider,
                annual_request,
                quarterly_request,
                cache,
                series,
                force_refresh=True,
                progress_callback=show_update_progress,
            )
            st.session_state[f"update_results_{provider}"] = results
            st.session_state[f"update_signature_{provider}"] = request_signature
            all_results = st.session_state.get("update_results_all")
            if st.session_state.get(
                "update_signature_all"
            ) == request_signature and isinstance(all_results, dict):
                refreshed_all_results = dict(all_results)
                refreshed_all_results[provider] = results
                st.session_state["update_results_all"] = refreshed_all_results
            progress_line.caption(
                f"{provider_label} recheck finished · "
                + " · ".join(
                    f"{result.frequency} {result.state} · {result.rows:,} rows stored"
                    for result in results
                )
            )

    def recheck_all_databases() -> None:
        """Recheck selected history for every provider and frequency."""
        with st.spinner("Rechecking selected annual and quarterly history…"):
            for provider in ("imf", "oecd", "bis"):
                clear_provider_coverage(provider)
            all_results = update_all_providers(
                annual_request,
                quarterly_request,
                cache,
                series,
                force_refresh=True,
                progress_callback=show_update_progress,
            )
            st.session_state["update_results_all"] = all_results
            st.session_state["update_signature_all"] = request_signature
            for provider, results in all_results.items():
                st.session_state[f"update_results_{provider}"] = results
                st.session_state[f"update_signature_{provider}"] = request_signature
            progress_line.caption(
                "All-database recheck finished · "
                + " · ".join(
                    f"{provider.upper()} "
                    + ", ".join(
                        f"{result.frequency} {result.state} ({result.rows:,} rows)"
                        for result in results
                    )
                    for provider, results in all_results.items()
                )
            )

    st.subheader("Provider updates")
    st.caption(
        "Update is incremental. Refetch history requests the full selected window "
        "again and keeps the database up to date with upserts."
    )
    action_columns = st.columns(4)
    with action_columns[0]:
        st.markdown("**All Provider**")
        if st.button(
            "Update all",
            key="update_all_providers",
            disabled=annual_request is None,
            help="Fill gaps and refresh recent periods; use fresh cache when available.",
        ):
            with st.spinner("Updating IMF, BIS, and OECD data…"):
                all_results = update_all_providers(
                    annual_request,
                    quarterly_request,
                    cache,
                    series,
                    progress_callback=show_update_progress,
                )
                st.session_state["update_results_all"] = all_results
                st.session_state["update_signature_all"] = request_signature
                for provider, results in all_results.items():
                    st.session_state[f"update_results_{provider}"] = results
                    st.session_state[f"update_signature_{provider}"] = request_signature
                progress_line.caption(
                    "All-provider update finished · "
                    + " · ".join(
                        f"{provider.upper()} "
                        + ", ".join(
                            f"{result.frequency} {result.state} ({result.rows:,} rows)"
                            for result in results
                        )
                        for provider, results in all_results.items()
                    )
                )
        if st.button(
            "Refetch all history",
            key="recheck_all_databases",
            disabled=annual_request is None,
            help="Fetch the full selected history from the chosen start date, bypass cache, and upsert.",
        ):
            recheck_all_databases()

    for column, provider in zip(
        action_columns[1:], ("imf", "oecd", "bis"), strict=True
    ):
        provider_label = provider.upper()
        paused = provider == "bis"
        with column:
            st.markdown(f"**{provider_label}**")
            if st.button(
                f"Update {provider_label}",
                key=f"update_provider_{provider}",
                disabled=annual_request is None or paused,
                help=(
                    "BIS updates are paused while the source is unavailable."
                    if paused
                    else "Fill gaps and refresh recent periods; use fresh cache when available."
                ),
            ):
                with st.spinner(f"Updating {provider_label} data…"):
                    results = update_provider(
                        provider,
                        annual_request,
                        quarterly_request,
                        cache,
                        series,
                        progress_callback=show_update_progress,
                    )
                    st.session_state[f"update_results_{provider}"] = results
                    st.session_state[f"update_signature_{provider}"] = request_signature
                    progress_line.caption(
                        f"{provider_label} update finished · "
                        + " · ".join(
                            f"{'Annual' if result.frequency == 'A' else 'Quarterly'} "
                            f"{result.state.replace('_', ' ')}"
                            for result in results
                        )
                    )
            if st.button(
                f"Refetch {provider_label} history",
                key=f"recheck_provider_{provider}",
                disabled=annual_request is None or paused,
                help=(
                    "BIS refetches are paused while the source is unavailable."
                    if paused
                    else "Fetch the full selected history from the chosen start date, "
                    "bypass cache, and upsert."
                ),
            ):
                recheck_provider_database(provider)

    st.subheader("Update results")
    current_results = []
    stale_results = False
    for provider in ("imf", "oecd", "bis"):
        results = st.session_state.get(f"update_results_{provider}")
        if not results:
            continue
        if st.session_state.get(f"update_signature_{provider}") != request_signature:
            stale_results = True
            continue
        current_results.extend(results)
    if current_results:
        st.dataframe(
            _update_status_frame(current_results), width="stretch", hide_index=True
        )
        missing_concepts = _missing_concept_frame(current_results)
        if not missing_concepts.empty:
            st.caption(
                "Concept counts indicate whether each concept returned data "
                "anywhere in the selected areas and periods; they do not "
                "measure country-by-country coverage."
            )
            with st.expander(
                f"Concepts with no observations anywhere ({len(missing_concepts)})"
            ):
                st.dataframe(missing_concepts, width="stretch", hide_index=True)
        errors = [
            f"{result.provider.upper()} {result.frequency}: {error}"
            for result in current_results
            for error in result.errors
        ]
        if errors:
            with st.expander(f"Provider request errors ({len(errors)})"):
                for error in errors:
                    st.error(error)
    elif stale_results:
        st.caption(
            "Previous update results are hidden because the request settings changed."
        )

    st.divider()
    st.subheader("Configured indicator glossary")
    st.caption(
        "All indicators and frequencies configured in the provider fetchers, "
        "independent of the selections above. It includes provider mappings, "
        "units, transformations, defaults, and paused-provider status."
    )
    st.dataframe(
        _indicator_glossary_frame(),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Market benchmark data")
    st.caption(
        "Daily adjusted market prices are stored separately from macro indicators. "
        "Updates refresh the latest stored week; refetch history downloads the full "
        "selected date range and upserts it. Fresh exact-range responses are reused "
        "for 12 hours."
    )
    st.caption(f"Benchmark database: `{paths['market_database']}`")
    st.caption(
        "Catalog series use the provider's index close or adjusted ETF close. "
        "Index levels are in index points and should be compared through returns."
    )
    with st.expander(f"Yahoo equity, sector, and bond catalog ({len(MARKET_SERIES)})"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "series": spec.code,
                        "label": spec.label,
                        "asset class": spec.asset_class,
                        "instrument": spec.instrument_type,
                        "area": spec.exposure_area,
                        "region": spec.region,
                        "equity sector": spec.sector,
                        "bond segment": spec.bond_segment,
                        "credit quality": spec.credit_quality,
                        "maturity": spec.maturity_band,
                        "quote currency": spec.quote_currency,
                        "currency hedged": spec.currency_hedged,
                        "Yahoo symbol": spec.provider_symbol,
                        "price basis": spec.price_basis,
                        "underlying index": spec.underlying_index,
                        "description": spec.description,
                    }
                    for spec in MARKET_SERIES
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    symbol_to_spec = {spec.provider_symbol: spec for spec in MARKET_SERIES}
    all_market_symbols = list(symbol_to_spec)
    global_symbols = [
        spec.provider_symbol
        for spec in MARKET_SERIES
        if spec.code
        in {
            "WORLD_DEVELOPED_IWDA",
            "GLOBAL_ALL_COUNTRY_ACWI",
            "GLOBAL_AGGREGATE_BNDW",
            "US_AGGREGATE_AGG",
        }
    ]
    equity_symbols = [
        spec.provider_symbol
        for spec in MARKET_SERIES
        if spec.asset_class == "equity" and not spec.sector
    ]
    sector_symbols = [spec.provider_symbol for spec in MARKET_SERIES if spec.sector]
    bond_symbols = [
        spec.provider_symbol for spec in MARKET_SERIES if spec.asset_class == "bond"
    ]
    market_start, market_actions = st.columns([2, 3])
    with market_start:
        market_start_date = st.date_input(
            "Benchmark history from",
            value=date(2000, 1, 1),
            min_value=date(1900, 1, 1),
            max_value=date.today(),
            key="market_benchmark_start",
        )
        market_preset = st.selectbox(
            "Market series selection",
            (
                "Global benchmarks",
                "All area equity indexes and ETFs",
                "All US equity sectors",
                "All bond series",
                "All market series",
                "Custom selection",
            ),
            key="market_series_preset",
        )
        preset_symbols = {
            "Global benchmarks": global_symbols,
            "All area equity indexes and ETFs": equity_symbols,
            "All US equity sectors": sector_symbols,
            "All bond series": bond_symbols,
            "All market series": all_market_symbols,
        }
        if market_preset == "Custom selection":
            selected_market_symbols = st.multiselect(
                "Series to update",
                options=all_market_symbols,
                default=global_symbols,
                format_func=lambda symbol: (
                    f"{symbol_to_spec[symbol].label} · "
                    f"{symbol_to_spec[symbol].exposure_area} · "
                    f"{symbol_to_spec[symbol].provider_symbol}"
                ),
                key="market_benchmark_symbols",
            )
        else:
            selected_market_symbols = preset_symbols[market_preset]
            st.caption(
                f"{len(selected_market_symbols)} series selected; the five-second "
                "provider pacing is applied between Yahoo requests."
            )
    market_store = MarketPriceStore(paths["home"])
    market_cache = MarketPriceCache(paths["home"])
    market_fetcher = _market_fetcher(paths["market_cache"] / "yfinance")
    market_progress = st.empty()

    def show_market_progress(message: str) -> None:
        market_progress.caption(f"⏳ {message}")

    with market_actions:
        st.markdown(f"**{len(selected_market_symbols)} benchmark(s) selected**")
        update_col, refetch_col = st.columns(2)
        with update_col:
            if st.button(
                "Update selected benchmarks",
                key="update_market_benchmark",
                disabled=not selected_market_symbols,
            ):
                results = []
                with st.spinner("Updating selected benchmark prices…"):
                    for symbol in selected_market_symbols:
                        try:
                            results.append(
                                update_market_series(
                                    symbol,
                                    market_start_date.isoformat(),
                                    market_store,
                                    market_cache,
                                    market_fetcher,
                                    progress_callback=show_market_progress,
                                )
                            )
                        except Exception as error:
                            results.append(
                                MarketUpdateResult(
                                    symbol=symbol,
                                    state="error",
                                    start_date=market_start_date.isoformat(),
                                    end_date=date.today().isoformat(),
                                    message=str(error),
                                )
                            )
                st.session_state["market_update_results"] = results
                st.session_state.pop("market_update_error", None)
        with refetch_col:
            if st.button(
                "Refetch selected histories",
                key="refetch_market_benchmark",
                disabled=not selected_market_symbols,
            ):
                results = []
                with st.spinner("Refetching selected benchmark histories…"):
                    for symbol in selected_market_symbols:
                        try:
                            results.append(
                                update_market_series(
                                    symbol,
                                    market_start_date.isoformat(),
                                    market_store,
                                    market_cache,
                                    market_fetcher,
                                    force_refresh=True,
                                    progress_callback=show_market_progress,
                                )
                            )
                        except Exception as error:
                            results.append(
                                MarketUpdateResult(
                                    symbol=symbol,
                                    state="error",
                                    start_date=market_start_date.isoformat(),
                                    end_date=date.today().isoformat(),
                                    message=str(error),
                                )
                            )
                st.session_state["market_update_results"] = results
                st.session_state.pop("market_update_error", None)
    market_results = st.session_state.get("market_update_results", [])
    if market_results:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "symbol": result.symbol,
                        "status": result.state.replace("_", " ").title(),
                        "range requested": f"{result.start_date} → {result.end_date}",
                        "rows upserted": result.rows,
                        "cache reused": result.cache_hit,
                        "details": result.message,
                    }
                    for result in market_results
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    coverage_rows = []
    recent_frames = []
    quarterly_frames = []
    for spec in MARKET_SERIES:
        market_prices = market_store.load(spec.provider_symbol)
        if market_prices.empty:
            continue
        coverage_rows.append(
            {
                "series": spec.code,
                "benchmark": spec.label,
                "asset class": spec.asset_class,
                "instrument": spec.instrument_type,
                "area": spec.exposure_area,
                "region": spec.region,
                "sector": spec.sector,
                "bond segment": spec.bond_segment,
                "symbol": spec.provider_symbol,
                "currency": spec.quote_currency,
                "first date": market_prices["date"].min(),
                "latest date": market_prices["date"].max(),
                "observations": len(market_prices),
                "latest close": float(market_prices["close"].iloc[-1]),
            }
        )
        recent_frames.append(market_prices.tail(10))
        quarterly_frames.append(aggregate_daily_market_prices(market_prices))
    if coverage_rows:
        st.markdown("**Stored benchmark coverage**")
        st.dataframe(pd.DataFrame(coverage_rows), width="stretch", hide_index=True)
        stored_market_catalog = market_store.catalog()
        with st.expander(
            f"Market metadata persisted with this database ({len(stored_market_catalog)})"
        ):
            st.dataframe(stored_market_catalog, width="stretch", hide_index=True)
        with st.expander("Recent benchmark observations"):
            st.dataframe(
                pd.concat(recent_frames, ignore_index=True).sort_values(
                    ["symbol", "date"], ascending=[True, False]
                ),
                width="stretch",
                hide_index=True,
            )
        quarterly_view = pd.concat(quarterly_frames, ignore_index=True)
        with st.expander("Derived quarterly benchmark view"):
            st.caption(
                "Quarter-end close uses the last available trading-day close in "
                "each quarter. Quarterly return is the simple percent change from "
                "the previous consecutive quarter; gaps remain blank. Daily stored "
                "observations are unchanged."
            )
            st.dataframe(
                quarterly_view.tail(60).sort_values(
                    ["symbol", "quarter"], ascending=[True, False]
                ),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info("No benchmark prices are stored yet.")

    st.divider()
    st.subheader("Stored provider databases")
    for provider in ("imf", "oecd", "bis"):
        database = paths[f"{provider}_database"]
        companion = database.with_name(f"{provider}_history.json")
        backups = list_backups(database)
        cache_entries = cache.entries(provider)
        stored_entries = series.entries(provider)
        stored_coverage = series.coverage(provider)
        with st.expander(provider.upper(), expanded=not database.exists()):
            st.caption(f"Database: `{database}`")
            st.caption(f"Response cache entries: {len(cache_entries)}")
            if not stored_coverage.empty:
                st.markdown("**Stored country and period coverage**")
                st.dataframe(
                    _coverage_summary(stored_coverage),
                    width="stretch",
                    hide_index=True,
                )
            if cache_entries:
                cache_status = []
                for entry in cache_entries:
                    request = entry["request"]
                    fresh = cache.exists_source(
                        source_name=str(entry["source"]),
                        ref_areas=request["areas"],
                        concepts=request["concepts"],
                        start_period=request["start_period"],
                        end_period=request["end_period"],
                        frequency=request["frequency"],
                    )
                    cache_status.append(
                        {
                            "source": entry["source"],
                            "frequency": request["frequency"],
                            "areas": ", ".join(request["areas"]),
                            "indicators": len(request["concepts"]),
                            "source queries": len(entry.get("provenance", [])),
                            "coverage": (
                                f"{request['start_period'] or 'first'} → "
                                f"{request['end_period'] or 'latest'}"
                            ),
                            "fetched at": entry["fetched_at"],
                            "cache": "fresh" if fresh else "expired",
                        }
                    )
                with st.expander(
                    f"Provider response cache details ({len(cache_status)})"
                ):
                    st.dataframe(
                        pd.DataFrame(cache_status), width="stretch", hide_index=True
                    )
            uploaded = st.file_uploader(
                f"Upload {provider.upper()} indicator database",
                type=["db", "sqlite", "sqlite3"],
                key=f"upload_{provider}_indicator_database",
                help="The uploaded file must contain a valid MacroPy indicator_series table.",
            )
            if uploaded is not None:
                with tempfile.TemporaryDirectory() as temporary_folder:
                    staged = Path(temporary_folder) / f"{provider}_history.db"
                    staged.write_bytes(uploaded.getvalue())
                    try:
                        validate_database(staged, provider)
                        confirm = st.checkbox(
                            f"Install this database and replace the current {provider.upper()} database",
                            key=f"confirm_upload_{provider}",
                        )
                        if st.button(
                            f"Install uploaded {provider.upper()} database",
                            key=f"install_upload_{provider}",
                            disabled=not confirm,
                        ):
                            install_indicator_database(staged, database, provider)
                            removed = cache.clear_provider(provider)
                            if companion.is_file():
                                create_backup(companion)
                            cache.rebuild_history(provider)
                            st.success(
                                f"Installed {provider.upper()} database, backed up the "
                                f"previous database, cleared {removed} stale response "
                                "cache entr(y/ies), and rebuilt its history companion."
                            )
                            st.rerun()
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Could not validate or install database: {error}")
            if database.is_file():
                if stored_entries:
                    metric_columns = st.columns(4)
                    metric_columns[0].metric("Request layers", len(stored_entries))
                    metric_columns[1].metric(
                        "Indicator layers",
                        f"{sum(int(entry['indicators']) for entry in stored_entries):,}",
                    )
                    metric_columns[2].metric(
                        "Max areas in a layer",
                        f"{max(int(entry['countries']) for entry in stored_entries):,}",
                    )
                    metric_columns[3].metric(
                        "Stored rows",
                        f"{sum(int(entry['rows']) for entry in stored_entries):,}",
                    )
                st.caption(
                    f"{len(backups)} of 3 database backups · "
                    f"`{database.parent / 'backups'}`"
                )
                if is_legacy_panel_database(database):
                    st.warning(
                        "This database uses MacroPy's previous panel-cache layout. "
                        "Migration creates a backup, moves cached panels to the "
                        "separate response cache, and rebuilds the indicator database."
                    )
                    if st.button(
                        f"Migrate {provider.upper()} database",
                        key=f"migrate_{provider}",
                    ):
                        try:
                            backup = migrate_legacy_panel_database(
                                provider, cache, database
                            )
                            st.success(
                                f"Migrated indicator data. Previous database backed up "
                                f"as `{backup.name}`."
                            )
                            st.rerun()
                        except (OSError, sqlite3.Error, ValueError, KeyError) as error:
                            st.error(f"Migration failed: {error}")
                if not companion.is_file():
                    st.warning("Provider history companion is missing.")
                if st.button(
                    f"Validate {provider.upper()} database", key=f"validate_{provider}"
                ):
                    try:
                        validate_database(database, provider)
                        st.success(
                            "SQLite integrity and indicator-series schema passed."
                        )
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Database validation failed: {error}")
                if st.button(
                    f"Back up {provider.upper()} database", key=f"backup_{provider}"
                ):
                    try:
                        created = create_backup(database)
                        st.success(f"Created `{created.name}`")
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Backup failed: {error}")
                if st.button(
                    f"Repair {provider.upper()} history companion",
                    key=f"repair_{provider}",
                ):
                    try:
                        if companion.is_file():
                            create_backup(companion)
                        cache.rebuild_history(provider)
                        st.success(
                            "History companion backed up and rebuilt from cache."
                        )
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Repair failed: {error}")
            else:
                st.warning("No indicator database exists yet.")
                if cache_entries:
                    st.info(
                        "Cached provider responses exist. Updating this provider can "
                        "rebuild its indicator database without another provider call."
                    )
                if backups:
                    st.warning("A database backup exists and can be restored.")
                    if st.button(
                        f"Restore latest {provider.upper()} backup",
                        key=f"restore_{provider}",
                    ):
                        try:
                            restored = restore_backup(backups[0], database)
                            cache.rebuild_history(provider)
                            st.success(
                                f"Restored `{restored.name}` and rebuilt history."
                            )
                            st.rerun()
                        except (OSError, sqlite3.Error, ValueError) as error:
                            st.error(f"Restore failed: {error}")
                elif companion.is_file():
                    st.warning(
                        f"`{companion.name}` exists without its database. Check for a "
                        "moved database before rebuilding from cache."
                    )
