"""Launch MacroPy locally with ``streamlit run app.py``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from macropy.analysis.economic.outlook import EconomicOutlook
from macropy.app.area_selectors import group_selectbox
from macropy.app.storage import (
    apply_home_root,
    ensure_home_directories,
    get_home_root,
)
from macropy.app.streamlit_data import render_data_tab
from macropy.app.streamlit_workflows import (
    render_econometric_research,
    render_forecast_comparison,
    render_investment_decision,
    render_macro_allocation,
)
from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.orchestration.fetcher_annual import AnnualFetcher
from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher
from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache


def _show_fetcher(fetcher: object | None, frequency: str) -> None:
    if fetcher is None:
        st.info(
            "Use Data to update the required provider series. Analysis reads the "
            "indicator databases and never fetches from providers."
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
analysis_series = ProviderIndicatorStore(paths["home"], read_only=True)
data_tab, analysis_tab, settings_tab = st.tabs(["Data", "Analysis", "Settings"])

with data_tab:
    render_data_tab(cache, paths)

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
            overview_group = group_selectbox(
                "Country group", default="G7", key="overview_country_group"
            )
            overview_annual_start = st.text_input("Annual start year", "1980")
            overview_quarterly_start = st.text_input("Quarterly start", "2000Q1")
            update_overview = st.form_submit_button("Run macro outlook")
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
                        cache=analysis_series,
                    )
                    stage = "quarterly data fetch"
                    quarterly = QuarterlyFetcher(
                        QuarterlyDataRequest(
                            groups=overview_group,
                            start=overview_quarterly_start,
                            use_source_cache=True,
                        ),
                        cache=analysis_series,
                    )
                st.session_state["annual_fetcher"] = annual
                st.session_state["quarterly_fetcher"] = quarterly
                st.success("Macro outlook is ready.")
            except Exception as error:
                st.error(
                    f"Macro outlook could not load stored data during {stage}: {error}"
                )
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
                annual_group = group_selectbox(
                    "Country group", default="G7", key="annual_country_group"
                )
                annual_start = st.text_input("Start year", "1980")
                annual_end = st.text_input("End year (blank for latest)", "")
                update_annual = st.form_submit_button("Load and analyze annual data")
            if update_annual:
                try:
                    request = AnnualDataRequest(
                        groups=annual_group,
                        start=annual_start,
                        end=annual_end or None,
                        use_source_cache=True,
                    )
                    with st.spinner("Loading stored annual indicator series…"):
                        fetcher = AnnualFetcher(request, cache=analysis_series)
                    st.session_state["annual_fetcher"] = fetcher
                    st.success("Annual analysis is ready.")
                except Exception as error:  # provider failures are shown in the app
                    st.error(f"Annual analysis could not be updated: {error}")
            _show_fetcher(st.session_state.get("annual_fetcher"), "annual")

        with quarterly_tab:
            st.subheader("Quarterly current-conditions monitor")
            with st.form("quarterly_request"):
                quarterly_group = group_selectbox(
                    "Country group", default="G7", key="quarterly_country_group"
                )
                quarterly_start = st.text_input("Start quarter", "2000Q1")
                quarterly_end = st.text_input("End quarter (blank for latest)", "")
                update_quarterly = st.form_submit_button(
                    "Load and analyze quarterly data"
                )
            if update_quarterly:
                try:
                    request = QuarterlyDataRequest(
                        groups=quarterly_group,
                        start=quarterly_start,
                        end=quarterly_end or None,
                        use_source_cache=True,
                    )
                    with st.spinner("Loading stored quarterly indicator series…"):
                        fetcher = QuarterlyFetcher(request, cache=analysis_series)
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
            render_forecast_comparison(analysis_series)
        with econometric_tab:
            render_econometric_research(analysis_series)

    with decision_tab:
        allocation_tab, investment_tab = st.tabs(
            ["Macro allocation", "Investment decision"]
        )
        with allocation_tab:
            render_macro_allocation(analysis_series)
        with investment_tab:
            render_investment_decision(analysis_series)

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
        st.caption(
            "Set `MACROPY_HOME` before launch to override the remembered folder."
        )
    with maintenance_tab:
        st.subheader("Application storage")
        st.write(f"Settings: `{paths['settings']}`")
        st.write(f"Data: `{paths['data']}`")
        st.write(f"Logs: `{paths['logs']}`")
        st.info(
            "Provider database validation, backups, and restore are under Data. "
            "Previous MacroPy panel-cache databases can be migrated from Data."
        )
