# Dataset storage and automated ingestion

Raw and exported datasets belong under this directory and should not be committed to Git.

## Automated tabular datasets

Place approved CSV or JSON files in:

```text
data/datasets/
```

The backend scanner reads up to 200 files and inspects up to 250,000 records per file. It recognises common aliases for crop, disease, date, location, weather and soil columns. It reports detected fields and descriptive counts.

The registry file `data/datasets/registry.json` is metadata only and is excluded from the data-file scan. It lists candidate sources, roles, licences and verification status.

## Important limitations

- The scanner does not download datasets automatically.
- It does not create missing weather or soil values.
- It does not join separate sources by crop name alone.
- It does not train a model or produce a validated disease forecast.
- Files must be reviewed for licence, provenance, schema and label quality before use.

See [dataset-sources.md](../docs/dataset-sources.md) and the project [README](../README.md) for source links and the acceptance checklist.
