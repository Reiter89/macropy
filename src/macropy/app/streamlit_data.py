"""Streamlit UI for explicit provider updates and indicator databases."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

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
from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache
from macropy.data.orchestration.provider_updates import (
    update_all_providers,
    update_provider,
)

__all__ = ["render_data_tab"]


def render_data_tab(cache: ProviderPanelCache, paths: dict[str, Path]) -> None:
    st.subheader("Provider data and indicator databases")
    st.caption(f"Indicator databases: `{paths['databases']}`")
    st.caption(f"Persistent provider-response cache: `{paths['provider_cache']}`")
    st.write(
        "Update provider series here. Matching fresh responses come from the "
        "separate persistent cache. Analysis reads the stored indicator series."
    )
    group = st.text_input("Country group or codes", "G7", key="data_group")
    annual_start = st.text_input("Annual start year", "1980", key="data_annual_start")
    quarterly_start = st.text_input(
        "Quarterly start", "2000Q1", key="data_quarterly_start"
    )
    annual_indicator_set = st.selectbox(
        "Annual IMF indicator set", ("default", "all"), key="data_annual_indicators"
    )
    quarterly_indicator_set = st.selectbox(
        "Quarterly IMF indicator set",
        ("default", "all"),
        key="data_quarterly_indicators",
    )
    force_refresh = st.checkbox(
        "Force provider requests, even when matching cache entries are fresh",
        key="data_force_refresh",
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
            indicators=quarterly_indicator_set,
            start=quarterly_start,
            use_source_cache=True,
        )
    except (TypeError, ValueError) as error:
        st.error(f"Check the provider update request: {error}")
        annual_request = quarterly_request = None

    series = ProviderIndicatorStore(paths["home"])
    buttons = st.columns(4)
    for column, provider in zip(buttons[:3], ("imf", "bis", "oecd")):
        if column.button(
            f"Update {provider.upper()}",
            key=f"update_provider_{provider}",
            disabled=annual_request is None,
        ):
            with st.spinner(f"Updating {provider.upper()} data…"):
                st.session_state[f"update_results_{provider}"] = update_provider(
                    provider,
                    annual_request,
                    quarterly_request,
                    cache,
                    series,
                    force_refresh=force_refresh,
                )
    if buttons[3].button(
        "Update all providers",
        key="update_all_providers",
        disabled=annual_request is None,
    ):
        with st.spinner("Updating IMF, BIS, and OECD data…"):
            st.session_state["update_results_all"] = update_all_providers(
                annual_request,
                quarterly_request,
                cache,
                series,
                force_refresh=force_refresh,
            )

    for provider in ("imf", "bis", "oecd"):
        results = st.session_state.get(f"update_results_{provider}")
        if results:
            st.markdown(f"**{provider.upper()} update**")
            st.dataframe(
                pd.DataFrame([result.__dict__ for result in results]),
                width="stretch",
                hide_index=True,
            )
    all_results = st.session_state.get("update_results_all")
    if all_results:
        st.markdown("**Update all results**")
        st.dataframe(
            pd.DataFrame(
                [result.__dict__ for rows in all_results.values() for result in rows]
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    for provider in ("imf", "bis", "oecd"):
        database = paths[f"{provider}_database"]
        companion = database.with_name(f"{provider}_history.json")
        backups = list_backups(database)
        cache_entries = cache.entries(provider)
        stored_entries = series.entries(provider)
        with st.expander(provider.upper(), expanded=not database.exists()):
            st.caption(f"Database: `{database}`")
            st.caption(f"Response cache entries: {len(cache_entries)}")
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
                            "coverage": (
                                f"{request['start_period'] or 'first'} → "
                                f"{request['end_period'] or 'latest'}"
                            ),
                            "fetched at": entry["fetched_at"],
                            "cache": "fresh" if fresh else "expired",
                        }
                    )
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
                st.caption(f"Stored request layers: {len(stored_entries)}")
                if stored_entries:
                    st.dataframe(
                        pd.DataFrame(stored_entries), width="stretch", hide_index=True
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
