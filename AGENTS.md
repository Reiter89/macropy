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

- `data/`: provider fetchers, normalization, panel construction, contracts,
  cache, and storage.
- `transformation/`, `indicators/`, `analysis/`, `modelling/`, `evaluation/`,
  `suggestion/`, `decision.py`: research calculations and workflow composition.
- `plots/` and `presentation/`: display helpers. Core calculations must not
  import Streamlit or plotting modules.
- `config/`: provider, region, profile, schema, and plot configuration.
- `notebooks/`: reference workflows for overview, annual structure, quarterly
  monitoring, forecasts, research, allocation, and decisions.

No sibling repository is a runtime dependency. Keep provider-specific fetching
separate and normalize through existing MacroPy data contracts and builders.

## Application storage and online data

The local app uses one selected MacroPy home with `user/settings.json`,
`data/databases/`, and `logs/`. `MACROPY_HOME` takes precedence over the
remembered home. Database paths must come from `macropy.storage` helpers.

Durable online provider data uses provider-specific SQLite databases for IMF,
BIS, and OECD. Keep companion history/provenance files beside each database and
backups in that provider's `backups/` folder. Create a provider database only
after a successful explicit fetch; never create an empty database at app
startup. If a database is absent but backups or companions exist, show recovery
guidance before offering a new data path. Validate databases before restore,
back up before replacement, and retain at most three app-created backups.

The app uses SQLite provider caches and never imports or migrates old Parquet
panels. The package's explicit Parquet `LocalCache` API remains separate from
the app. The secondary reader's short-lived in-memory TTL cache is also
separate. Cache keys must be deterministic. Preserve existing retry, rate-limit,
and freshness defaults unless the user authorizes a change. The app must not
fetch online data on startup or on a routine Streamlit rerun.

Ask before changing network behavior, request limits, cache-key semantics,
SQLite schema/migrations, or persistence behavior unless the user's current
request explicitly authorizes the change. The user authorized the SQLite
provider-cache integration for the first app milestone.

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
