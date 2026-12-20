# Economic analysis

The supported `macropy` facade exposes annual and quarterly request
types, fetchers, normalized results, panel construction and storage, quality
contracts, indicator metadata, selected analysis objects, and macro decisions.

The workflow boundary is:

```text
provider fetcher -> normalized panel -> quality checks -> transformation
                 -> analysis or model -> decision or presentation
```

Provider-specific and research estimators remain experimental and should be
imported from their explicit subpackages. Forecast evaluation must use a
time-aware expanding or walk-forward design; see the
[statistical workflow conventions](../reference/statistical-workflows.md).
