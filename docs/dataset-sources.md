# Dataset sources and acceptance register

The live machine-readable register is [registry.json](../data/datasets/registry.json). It records intended use separately from actual readiness. A listed source is not automatically downloaded, verified or approved for model training.

## Core sources

| Source | Role | Coverage / limitation | Status |
|---|---|---|---|
| PlantVillage | Existing image benchmark and model baseline | 14 crop species, 38 classes; controlled backgrounds | Previously used |
| PlantDoc | External image validation | Multi-crop, natural-background images; taxonomy mapping required | Download and mapping pending |
| ETH Zurich wheat sequences | Disease progression and monitoring research | Wheat only; sequence and metadata inspection required | Download and audit pending |
| Zenodo soil-weather-disease candidate | Structured disease + soil + weather analysis | Catalogue reports 250,000 records; underlying data not verified | Candidate only |

## Government and institutional sources

- [India Open Government Data](https://data.gov.in/) — choose individual crop, pest/disease or agricultural datasets after checking metadata and update dates.
- [ICAR](https://icar.gov.in/) — use relevant research and extension guidance as evidence sources; verify publication-level reuse terms.
- [Soil Health Card](https://soilhealth.dac.gov.in/) — potential soil context; access and reuse permission must be confirmed.
- [India Meteorological Department](https://mausam.imd.gov.in/) — select official observation products and check location/time resolution and reuse terms.

These are portals or knowledge publishers, not one unified row-level training dataset.

## Acceptance checklist

1. Confirm original publisher, author, DOI/URL and version.
2. Read the dataset card, paper and licence.
3. Download the actual files and record checksums.
4. Inspect schema, label dictionary, units, dates and geographic coverage.
5. Check class balance, missing values, duplicates and suspicious synthetic patterns.
6. Verify disease labels and ground-truth collection process.
7. Keep original labels and create reviewed mappings when taxonomies differ.
8. Split by farm/plot/location/time to prevent leakage.
9. Do not join weather or soil records without defensible spatial and temporal keys.
10. Record download date, processing version and limitations.

## Data boundaries

PlantVillage and PlantDoc are image datasets and do not provide dependable matching soil/weather observations for every image. The ETH wheat dataset is valuable for longitudinal wheat research but cannot establish progression for all crops. The Zenodo candidate is the first source to inspect for tabular soil-weather-disease modelling; no performance claim should be made before validation.
