"""Launch MacroPy locally with ``streamlit run app.py``."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from macropy.analysis.outlook import EconomicOutlook
from macropy.app.backups import (
    create_backup,
    list_backups,
    restore_backup,
    validate_database,
)
from macropy.data.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.fetcher_annual import AnnualFetcher
from macropy.data.fetcher_quarterly import QuarterlyFetcher
from macropy.data.sqlite_cache import ProviderPanelCache
from macropy.app.streamlit_workflows import (
    render_econometric_research,
    render_forecast_comparison,
    render_investment_decision,
    render_macro_allocation,
)
from macropy.storage import (
    apply_home_root,
    ensure_home_directories,
    get_home_root,
)


def _show_fetcher(fetcher: object | None, frequency: str) -> None:
    if fetcher is None:
        st.info(
            "Set the request and choose Update analysis. Matching cached data is "
            "reused for 12 hours; missing or expired data is fetched automatically. "
            "No data is fetched on app startup."
        )
        return
    panel = fetcher.panel if frequency == "quarterly" else fetcher.store.panel
    st.caption(
        f"{len(panel):,} country-period rows · {len(panel.columns):,} indicators"
    )
    st.dataframe(panel.tail(100), width="stretch")
    result = fetcher.result
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "source": source.source,
                    "state": source.state,
                    "rows": source.rows,
                    "first period": source.first_period,
                    "latest period": source.latest_period,
                    "message": source.message,
                }
                for source in result.source_status
            ]
        ),
        width="stretch",
        hide_index=True,
    )


st.set_page_config(page_title="MacroPy", layout="wide")
st.title("MacroPy")
st.caption("Private economic research workspace")

paths = ensure_home_directories()
cache = ProviderPanelCache(paths["home"])
data_tab, analysis_tab, settings_tab = st.tabs(["Data", "Analysis", "Settings"])

with data_tab:
    st.subheader("Provider databases and backups")
    st.caption(f"Data folder: `{paths['databases']}`")
    st.caption(
        "Provider data is fetched by the relevant analysis workflow. This page "
        "manages its SQLite databases and backups."
    )
    for provider in ("imf", "bis", "oecd"):
        database = paths[f"{provider}_database"]
        companion = database.with_name(f"{provider}_history.json")
        backups = list_backups(database)
        with st.expander(provider.upper(), expanded=not database.exists()):
            if database.is_file():
                st.write(f"Database: `{database}`")
                try:
                    st.caption(f"{len(cache.entries(provider))} cached request(s)")
                except (OSError, sqlite3.Error, ValueError) as error:
                    st.error(f"Could not inspect provider database: {error}")
                st.caption(
                    f"{len(backups)} of 3 backups · `{database.parent / 'backups'}`"
                )
                if not companion.is_file():
                    st.warning("Provider history companion is missing.")
                if st.button(
                    f"Validate {provider.upper()} database", key=f"validate_{provider}"
                ):
                    try:
                        validate_database(database)
                        st.success("SQLite integrity and provider table checks passed.")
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
                        cache.rebuild_history(provider)
                        st.success("History companion rebuilt from SQLite.")
                    except (OSError, sqlite3.Error, ValueError) as error:
                        st.error(f"Repair failed: {error}")
            else:
                st.warning("No provider database exists yet.")
                if backups:
                    st.warning("A backup exists; restore it before updating analysis.")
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
                elif companion.exists():
                    st.warning(
                        f"Companion file `{companion.name}` exists. Check whether its "
                        "database was moved before updating analysis."
                    )
                else:
                    st.caption(
                        "The database and history companion are created after the "
                        "first successful analysis-triggered provider fetch."
                    )
    st.divider()
    st.caption("SQL database import can be added here as a later maintenance action.")

with analysis_tab:
    overview_tab, economy_tab, research_tab, decision_tab = st.tabs(
        ["Overview", "Economy", "Forecasts & Research", "Allocation & Decisions"]
    )

    with overview_tab:
        st.subheader("Macro outlook")
        st.write(
            "The current main outlook combines annual structural context and "
            "quarterly monitoring."
        )
        with st.form("overview_request"):
            overview_group = st.text_input("Country group", "G7")
            overview_annual_start = st.text_input("Annual start year", "1980")
            overview_quarterly_start = st.text_input("Quarterly start", "2000Q1")
            update_overview = st.form_submit_button("Update macro outlook")
        if update_overview:
            stage = "annual data fetch"
            try:
                with st.spinner("Updating annual and quarterly outlook data…"):
                    annual = AnnualFetcher(
                        AnnualDataRequest(
                            groups=overview_group,
                            start=overview_annual_start,
                            use_source_cache=True,
                        ),
                        cache=cache,
                    )
                    stage = "quarterly data fetch"
                    quarterly = QuarterlyFetcher(
                        QuarterlyDataRequest(
                            groups=overview_group,
                            start=overview_quarterly_start,
                            use_source_cache=True,
                        ),
                        cache=cache,
                    )
                st.session_state["annual_fetcher"] = annual
                st.session_state["quarterly_fetcher"] = quarterly
                st.success("Macro outlook is ready.")
            except Exception as error:
                st.error(f"Macro outlook failed during {stage}: {error}")
                with st.expander("Technical details"):
                    st.exception(error)
        annual = st.session_state.get("annual_fetcher")
        quarterly = st.session_state.get("quarterly_fetcher")
        if annual is not None and quarterly is not None:
            try:
                outlook = EconomicOutlook.from_fetchers(annual, quarterly)
                st.dataframe(outlook.integrated_snapshot(), width="stretch")
                st.markdown("#### Quarterly cycle assessment")
                st.dataframe(outlook.cycle_assessment(), width="stretch")
            except (KeyError, ValueError) as error:
                st.info(f"The current panels do not support this view yet: {error}")
        else:
            st.info(
                "Update annual and quarterly analyses to show the integrated outlook."
            )

    with economy_tab:
        annual_tab, quarterly_tab = st.tabs(["Annual structure", "Quarterly monitor"])
        with annual_tab:
            st.subheader("Annual structural analysis")
            with st.form("annual_request"):
                annual_group = st.text_input("Country group or codes", "G7")
                annual_start = st.text_input("Start year", "1980")
                annual_end = st.text_input("End year (blank for latest)", "")
                update_annual = st.form_submit_button("Update annual analysis")
            if update_annual:
                try:
                    request = AnnualDataRequest(
                        groups=annual_group,
                        start=annual_start,
                        end=annual_end or None,
                        use_source_cache=True,
                    )
                    with st.spinner("Updating annual analysis…"):
                        fetcher = AnnualFetcher(request, cache=cache)
                    st.session_state["annual_fetcher"] = fetcher
                    st.success("Annual analysis is ready.")
                except Exception as error:  # provider failures are shown in the app
                    st.error(f"Annual analysis could not be updated: {error}")
            _show_fetcher(st.session_state.get("annual_fetcher"), "annual")

        with quarterly_tab:
            st.subheader("Quarterly current-conditions monitor")
            with st.form("quarterly_request"):
                quarterly_group = st.text_input("Country group or codes", "G7")
                quarterly_start = st.text_input("Start quarter", "2000Q1")
                quarterly_end = st.text_input("End quarter (blank for latest)", "")
                update_quarterly = st.form_submit_button("Update quarterly analysis")
            if update_quarterly:
                try:
                    request = QuarterlyDataRequest(
                        groups=quarterly_group,
                        start=quarterly_start,
                        end=quarterly_end or None,
                        use_source_cache=True,
                    )
                    with st.spinner("Updating quarterly analysis…"):
                        fetcher = QuarterlyFetcher(request, cache=cache)
                    st.session_state["quarterly_fetcher"] = fetcher
                    st.success("Quarterly analysis is ready.")
                except Exception as error:  # provider failures are shown in the app
                    st.error(f"Quarterly analysis could not be updated: {error}")
            _show_fetcher(st.session_state.get("quarterly_fetcher"), "quarterly")

    with research_tab:
        forecast_tab, econometric_tab = st.tabs(
            ["Forecast comparison", "Econometric research"]
        )
        with forecast_tab:
            render_forecast_comparison(cache)
        with econometric_tab:
            render_econometric_research(cache)

    with decision_tab:
        allocation_tab, investment_tab = st.tabs(
            ["Macro allocation", "Investment decision"]
        )
        with allocation_tab:
            render_macro_allocation(cache)
        with investment_tab:
            render_investment_decision(cache)

with settings_tab:
    user_settings_tab, maintenance_tab = st.tabs(["User", "Maintenance"])
    with user_settings_tab:
        st.subheader("User and storage")
        st.write(f"Selected home: `{get_home_root()}`")
        configured_home = st.text_input("MacroPy home folder", str(get_home_root()))
        if st.button("Use this home folder"):
            try:
                apply_home_root(Path(configured_home))
                st.success("Home folder selected.")
                st.rerun()
            except (OSError, ValueError) as error:
                st.error(f"Could not select this home folder: {error}")
        st.caption("Set `MACROPY_HOME` before launch to override the remembered folder.")
    with maintenance_tab:
        st.subheader("Application storage")
        st.write(f"Settings: `{paths['settings']}`")
        st.write(f"Data: `{paths['data']}`")
        st.write(f"Logs: `{paths['logs']}`")
        st.info(
            "Provider database validation, backups, and restore are under Data. "
            "SQL database import is a planned maintenance workflow."
        )
