# MacroPy Codex Instructions

MacroPy is a private, local economic research package and Streamlit application.
Use Python 3.12, pip/venv, the `src/macropy/` layout, and plain Python
configuration. Do not optimize for public package publication.

## Working style and privacy

- Keep changes scoped and preserve user changes. Do not commit, push, publish,
  upload, or rename the package unless asked.
- Treat local databases, logs, and research data as private. Avoid inspecting
  raw data unless needed; prefer schemas and synthetic samples.
- Never log secrets or full private data rows.
- Use `logging.getLogger(__name__)`; library imports must not configure file
  logging or create directories.
- Prefer the repository's `.venv` or `venv`. Do not introduce conda.

## Architecture

MacroPy is an independent economic and market-analysis tool. The library lives
in `src/macropy/`; the Streamlit app entry point is `app.py`, with app-specific
orchestration and management in `src/macropy/app/`.

- `data/`: shared contracts, catalog access, independent provider adapters
  under `fetchers/{imf,bis,oecd}/`, provider mapping, orchestration, readers, and storage.
- `analysis/`: economic analysis plus `indicators/`, `modelling/`, `evaluation/`,
  `suggestion/`, and `transformation/` subpackages.
- `plots/` and `presentation/`: display helpers. Core calculations must not
  import Streamlit or plotting modules.
- `config/`: provider, region, profile, schema, and plot configuration.
- `notebooks/`: reference workflows for overview, annual structure, quarterly
  monitoring, forecasts, research, allocation, and decisions.

No sibling repository is a runtime dependency. Name provider adapters
`fetcher_<provider>[_<frequency>]` and keep them grouped under
`data/fetchers/<provider>/`. Keep series and provider configuration under
`config/data/`. Map provider outputs under `data/mapping/<provider>/`, then use
the canonical observation contract. Cross-provider update coordination belongs
under `data/orchestration/`.

## Application storage and online data

The local app uses one selected MacroPy home with `user/settings.json`,
`data/databases/`, `data/cache/`, and `logs/`. `MACROPY_HOME` takes precedence over the
remembered home. Database paths must come from `macropy.storage` helpers.

Normalized IMF, BIS, and OECD indicator observations live in provider-specific
SQLite databases. Store source, frequency, concept, area, period, value, and
forecast status; annual and quarterly concepts are separate series layers.
Fetched provider panels live in a separate persistent response cache under
`data/cache/provider_panels/`. Reuse exact fresh response-cache entries for up
to 12 hours; Data can force a provider refresh. Keep history/provenance files
beside each provider database and backups in that provider's `backups/` folder.
Create a provider database only after a successful explicit update; never
create an empty database at app startup. If a database is absent but backups,
companions, or cached responses exist, show recovery guidance. Validate before
restore or upload/install, back up before replacement, clear stale response
cache entries after database installation, and retain at most three app-created
database backups. Offer explicit migration for the previous `panel_cache`
database schema.

Data is the only app area that starts provider requests. Analysis reads stored
indicator series and cannot fetch online data. The app never imports old
Parquet panels. The package's explicit Parquet `LocalCache` API remains
separate from app storage. The secondary reader's short-lived in-memory TTL
cache is also separate. Cache keys must be deterministic. Preserve existing
retry, rate-limit, and freshness defaults unless the user authorizes a change.
The app must not fetch online data on startup or on a routine Streamlit rerun.

Ask before changing network behavior or request limits unless the user's
current request explicitly authorizes the change. The user authorized the
separate persistent response cache, normalized indicator databases, Data-tab
updates, read-only Analysis workflow, and legacy panel-cache migration.

## Code and testing conventions

- Use explicit imports and `__all__` for public modules. Keep optional app
  dependencies out of core import paths.
- Prefer existing data contracts, source metadata, and panels over parallel
  models. Keep request-specific details in data/config layers, not Streamlit
  components.
- Use focused tests with mocked network calls and temporary databases. Do not
  test against live providers by default.
- For time series, cover frequency, sortedness, missing periods, and boundaries.
  Use numeric tolerances where exact floating-point equality is not guaranteed.
- For plots, use a non-interactive backend and assert figures/axes exist.
- Run focused checks first. Do not commit or push as part of implementation.

## FinancePy conventions that apply

Carry over the selected-home pattern, atomic settings writes, explicit user
actions, provider-specific databases and backups, database validation and
recovery, and separation between app orchestration and library computation.
FinancePy workbook generation, personal-finance parsers and analyzers, DeGiro
imports, and FinancePy-specific storage paths do not apply.
