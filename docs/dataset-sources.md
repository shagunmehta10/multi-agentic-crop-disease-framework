# Dataset and external-data register

| Source | Planned role | Important limitation |
|---|---|---|
| PlantVillage | Training data; 14 crop species and 38 crop-health classes | Controlled backgrounds can create a domain gap with field photos |
| PlantDoc | External evaluation on natural-background images | Class labels and taxonomy need mapping to PlantVillage |
| ETH Zurich wheat progression dataset | Follow-up sequence experiment | Wheat-specific; do not generalize sequence coverage to all crops |
| NASA POWER daily API | Weather context | Requires a location and date; image datasets do not automatically provide these |

## Data handling checklist

- Record dataset version, download date, original licence, and citation.
- Preserve original labels and create an explicit mapping file when taxonomies differ.
- Split training and validation data to avoid leakage; keep external evaluation separate.
- Do not commit raw images or API credentials.
- Do not claim weather-image correlation without trustworthy location/date metadata.

## Source links

- PlantVillage: https://huggingface.co/datasets/mohanty/PlantVillage
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset
- Wheat progression: https://doi.org/10.3929/ethz-b-000739194
- NASA POWER API: https://power.larc.nasa.gov/docs/services/api/temporal/daily/
