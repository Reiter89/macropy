# MacroPy application development plan

## Goal

Build a local, single-user Streamlit application for the existing MacroPy
economic and market-analysis workflows. The first milestone is a running app
that exposes current notebook workflows. It does not add new analytical
capabilities. Index data may be integrated later.

The application should follow FinancePy's local application conventions where
they fit MacroPy: one selected home, `user/` settings, `logs/`, `data/`, explicit
maintenance actions, durable provider databases, companion files, and backups.
Workbook and broker-export workflows do not apply.

## Current repository boundary

MacroPy is a standalone package under `src/macropy/`. It currently includes
fetchers for IMF, BIS, and OECD data, data normalization and panel-building
workflows, analysis and modelling modules, plots, and notebooks. The notebooks
are the current user-facing workflows. The repository has no workbook or
DeGiro workflow.

The package retains a Parquet `LocalCache` API for explicit non-app workflows.
The application does not read or import those old Parquet panels. Its persistent
cache is SQLite. The separate `EconomicDataReader` has a short-lived in-memory
TTL cache, which remains separate from provider databases.

## Proposed application layout

- **Data:** provider status, stored-data coverage, database maintenance, backup,
  restore, and a future SQL database import action.
- **Analysis:** Overview, Economy, Forecasts & Research, and Allocation &
  Decisions.
- **Settings:** selected home folder and user settings.

Provider data actions live inside their corresponding analysis workflows. The
analysis update reuses matching SQLite cache entries for up to 12 hours, then
fetches missing or expired entries automatically. Replacing an existing entry
backs up that provider database first.

This layout reorganizes the existing notebook workflows into a small number of
app areas. The app should call existing package workflows rather than duplicate
analysis logic.

## Data and storage design

### Home folder

Use one selected local MacroPy home with a layout analogous to FinancePy:

```text
MacroPy home/
  user/
    settings.json
  data/
    databases/
      imf/
      bis/
      oecd/
    ... provider companion files alongside their databases ...
  logs/
```

Use a `MACROPY_HOME` environment override and a small per-user pointer to
remember the selected home, following FinancePy's home-selection convention.
Do not import or migrate existing Parquet panels. Keep the `LocalCache` package
API isolated from the app's SQLite cache.

### SQLite databases

Use SQLite, matching FinancePy's durable database type. Keep provider fetchers
separate and persist their successful results in provider-specific databases
(initially IMF, BIS, and OECD). Store enough query and observation provenance
to identify the source, frequency, concepts, areas, period coverage, and fetch
time. Build combined analysis panels from the provider data using existing
MacroPy normalization and panel-building code.

The first successful explicit fetch for a provider creates that provider's
database and companion files. Do not create an empty database on app startup.
If a database is missing but backups or companion files exist, show the
FinancePy-style restore/check-location guidance before offering initialization.
Before replacing an existing database during a controlled install or migration,
create a backup. Retain up to three app-created database backups per provider.

Use sibling companion files for provider history/provenance. Keep transient
response caching and persistent source-panel caching distinct, with documented
keys and TTLs. Reuse current reader TTL and request throttling behavior where
applicable. SQLite is the app's durable source cache; old Parquet panels are not
read or migrated by the app.

### FinancePy conventions to carry over

- One selected home folder and atomic settings persistence.
- User, data, and logs folders with paths resolved through shared helpers.
- Service/provider-specific storage with colocated companion files and
  per-provider `backups/` folders.
- Explicit user-initiated fetch, backup, restore, repair, and database
  initialization actions.
- No empty database creation at startup; detect backups/companions before
  offering a new initialization path.
- Validate databases before restore or replacement, back up before replacement,
  and retain a bounded set of backups.
- Keep path selection and app orchestration in an `app/` package; keep
  computation in library modules and keep core modules free of Streamlit
  imports.
- Preserve mocked/offline tests for network and storage behavior.

FinancePy-specific workbook generation, workbook backups, DeGiro inbox and
snapshot reconciliation, currency settings, and personal-finance dashboard
groups do not apply to the initial MacroPy app.

## Delivery phases

1. **Reconcile split-era instructions and contracts.** Update stale FinancePy
   guidance in `AGENTS.md` without discarding its existing user edits. Record
   MacroPy boundaries, privacy rules, provider/cache behavior, and the app
   conventions above.
2. **Specify provider persistence.** Map IMF, BIS, and OECD output schemas and
   request cache keys to SQLite tables, provenance companions, and backup/
   restore behavior. Existing Parquet caches are intentionally out of scope.
3. **Add home and settings management.** Implement shared path/settings helpers
   for `MACROPY_HOME`, home selection, `user/settings.json`, `data/`, and
   `logs/`, without import-time directory or logging side effects.
4. **Add database and fetch integration.** Persist successful online fetches
   in the provider databases; reuse existing normalization, rate-limit, retry,
   and in-memory TTL behavior. Add status, automatic stale-data refresh, backup,
   restore, and repair controls.
5. **Build the Streamlit shell.** Add the app entry point with FinancePy's
   top-level Data, Analysis, and Settings tabs. Put Overview, Economy, Forecasts
   & Research, and Allocation & Decisions under Analysis. Trigger fetch/update
   from the corresponding analysis workflow.
6. **Document and verify the first run.** Add setup/launch and storage guidance,
   then verify offline startup, cached-data use, and a mocked successful fetch
   writing its provider database and companions. Live provider checks remain
   opt-in.

## First milestone acceptance criteria

- Streamlit launches locally from the repository's supported environment.
- The app uses one selected home and clearly displays its user, data, and logs
  locations.
- Existing notebook workflows are represented in the proposed app groups and
  call existing MacroPy APIs.
- A provider fetch is explicit and triggered by an analysis update. Successful
  fetched data is persisted to the
  matching SQLite database with companion metadata and bounded backups.
- Existing reader TTL and request-limit behavior is preserved; the app uses
  SQLite for persistent source panels and does not read old Parquet caches.
- Missing databases with backups or companions prompt recovery checks; a new
  empty database is not created on app startup.
- The first app does not introduce new analysis features or require live
  provider access just to start.

## Repository note

`AGENTS.md` had a local modification and stale FinancePy architecture guidance.
The relevant local privacy, workflow, and safety conventions have been carried
into its MacroPy-specific guidance.

## Implementation status

- Replaced the stale FinancePy-specific guidance with MacroPy architecture,
  data, privacy, and application conventions while retaining its relevant local
  workflow and safety instructions.
- Added a selected-home/settings module and SQLite provider panel caches. The
  app does not read or migrate old Parquet panels.
- Analysis updates reuse matching SQLite cache entries for 12 hours and fetch
  missing or expired entries automatically. Replacing an entry backs up its
  provider database first. Existing short-lived reader TTL and provider
  retry/rate-limit behavior remain configured.
- Added the FinancePy-style Data / Analysis / Settings shell, with Overview,
  Economy, Forecasts & Research, and Allocation & Decisions under Analysis.
  Data loading is triggered by the corresponding analysis update action and
  Data provides status and maintenance actions.
- Wired the notebook workflows for annual/quarterly outlook, forecast
  comparison, exploratory PCA, fixed-effects and VAR research, synthetic-FCI
  macro allocation, and quality-aware investment decisions. Advanced PMG, GMM,
  VECM, and walk-forward allocation calibration remain opt-in as in the
  notebooks.
- Streamlit initial render and SQLite save/load/backup/restore smoke checks
  passed. The focused pytest run could not finish cleanly because the sandbox
  denied access while pytest was managing its temporary directory; this needs
  rerunning in the user's normal development environment.

Live provider behavior and model results still need a user-run review from the
Streamlit interface. No live provider calls were made during this implementation.
