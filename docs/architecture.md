# System architecture

## Current operating mode

The application uses a dataset-first workflow. It recursively discovers approved JPG, JPEG, PNG and WebP images already present in the configured backend image directory (`data/image_datasets/` by default). It does not expose a browser image-upload endpoint and does not call an external weather API.

Structured CSV and JSON files under `data/datasets/` are inspected separately by the dataset catalogue. The catalogue reports observed schema coverage and crop/disease counts; it does not currently join structured records to image cases or infer missing values.

## Agent responsibilities

1. **Vision Agent** — runs the existing MobileNetV2 model against a discovered dataset image and returns a supported PlantVillage class prediction. Missing model files, invalid outputs, low scores and crop mismatches stop downstream processing. The score is an uncalibrated softmax value, not a disease probability.
2. **Reasoning Agent** — retrieves traceable crop/disease context using TF-IDF by default, with optional Chroma retrieval. It separates reviewed, exact crop/disease treatment-authorizing records from general references and PlantExpertVQA context cards.
3. **Treatment Agent** — independently checks exact crop/disease matching, source validity, full-text review status and explicit treatment authorization. Without all required evidence, treatment is blocked. The current implementation does not generate pesticide products, dosages or spray schedules.
4. **Monitoring Agent** — validates a dated, user-reported follow-up trend. Worsening or uncertain reports request expert reassessment. Automated image progression comparison is not implemented.

## Orchestration

LangGraph owns the shared typed state and transitions:

```text
Dataset image -> Vision -> Reasoning -> Treatment -> Monitoring -> Report
                         |              |
                         +--------------+-> Report when evidence/treatment is blocked
Monitoring (worsening) -> one bounded reasoning re-evaluation -> Treatment -> Report
```

The graph supports one bounded feedback retry when a worsening follow-up is present in its state. The current batch API starts from dataset images and does not itself create a later follow-up observation. Monitoring therefore reports that it is awaiting follow-up unless such state is supplied by an integrating caller. Do not describe batch processing as a completed real-world feedback loop.

## Data and persistence

- `data/datasets/`: approved structured CSV/JSON files for schema inspection and descriptive analysis.
- `data/image_datasets/`: approved image files used by the Vision Agent.
- `data/knowledge_base/`: curated agricultural evidence and optional PlantExpertVQA knowledge cards.
- SQLite is used locally; PostgreSQL is supported through `DATABASE_URL` for hosted case history.
- Case reports retain model prediction, evidence citations, treatment gate outcome, monitoring status and limitations.

Raw datasets and trained model weights should be stored outside Git where size, privacy or licence terms require it. Preserve source attribution, dataset version and licence.

## API

- `GET /health` — service health.
- `GET /workflow/status` — dataset-first mode and available image count.
- `GET /datasets` — inspect local structured CSV/JSON files.
- `GET /datasets/images` — list discovered image paths.
- `GET /datasets/registry` — source register.
- `POST /datasets/analyse` — descriptive analysis of structured records.
- `POST /workflow/run` — run the multi-agent workflow over existing dataset images.
- `GET /cases` and `GET /cases/{case_id}` — persisted case history.
- `GET /docs` — interactive API documentation.

The legacy `POST /diagnose` image-upload route and `/weather/daily` endpoint are not part of the current API.

## Evaluation and limitations

- The MobileNetV2 baseline was previously evaluated on a held-out PlantVillage split (94.67% accuracy and 93.41% macro F1, as recorded in project experiment artifacts). These metrics do not establish field accuracy.
- PlantDoc external evaluation and ETH wheat sequence evaluation remain separate pending tasks until their data are downloaded, audited and evaluated.
- PlantExpertVQA cards can add context but cannot authorize treatment.
- The dataset catalogue performs descriptive analysis only; it does not establish causality or validated forecasting.
- Follow-up trends are user-reported. No image-based progression score or treatment-effect conclusion is generated.
- Qualified agricultural review remains necessary before action.
