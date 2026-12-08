# AgroMultiAgent — Automated Crop Disease Intelligence

AgroMultiAgent is a research prototype for analysing approved crop and disease datasets, reviewing environmental context, and preparing evidence-aware outputs. The current development direction is **dataset-driven automation**: the dashboard does not ask a user to upload a leaf image for each run.

> **Research status:** The project is being migrated from an image-upload-first prototype. The PlantVillage MobileNetV2 baseline previously achieved 94.67% accuracy on its held-out PlantVillage test split. This is not field accuracy. The new structured-data pipeline is under development and must not be described as a validated all-crop disease forecasting system.

## Current architecture

```text
Approved local datasets (CSV / JSON)
              |
      Dataset ingestion
      schema + quality scan
              |
       Disease analysis
      crop/disease coverage
              |
        Reasoning stage
   available evidence + gaps
              |
       Treatment stage
  conservative expert-review gate
              |
       Monitoring stage
  checks linked dated observations
              |
       Dashboard + source history
```

The automated dataset workflow is orchestrated with LangGraph. It does not infer missing soil/weather values, join unrelated records, generate pesticide dosages, or claim treatment effectiveness. A real closed loop requires later observations linked to the same farm/plot/case and reviewed outcomes.

## Dataset sources and roles

The machine-readable source register is [data/datasets/registry.json](data/datasets/registry.json). The dashboard reads it through `GET /datasets/registry`.

| Source | Intended role | Current status |
|---|---|---|
| [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) | Existing 38-class image-model baseline | Used previously; controlled-image limitation |
| [PlantDoc](https://github.com/ai-agriculture-circuits-and-systems/plant_doc_detection) | External image evaluation | Download, label mapping and evaluation required |
| [ETH wheat time-series](https://doi.org/10.3929/ethz-b-000739194) | Wheat progression and monitoring research | Download and provenance audit required |
| [Zenodo soil-weather-disease candidate](https://doi.org/10.5281/zenodo.19885786) | Structured crop/disease/soil/weather analysis | High-priority candidate; actual files and provenance not yet verified |
| [India Open Government Data](https://data.gov.in/) | Indian crop/disease context | Select and review individual datasets |
| [ICAR](https://icar.gov.in/) | Agricultural evidence and treatment guidance | Knowledge source; check each publication |
| [Soil Health Card](https://soilhealth.dac.gov.in/) | Soil context | Data access and reuse permission require confirmation |
| [IMD](https://mausam.imd.gov.in/) | Official weather observations | Select a suitable product and verify reuse terms |

There is no single verified source here that covers all crops, all diseases, and matching field-level soil/weather observations. PlantVillage and PlantDoc are image sources; the ETH dataset is wheat-specific. The Zenodo candidate must not be treated as trusted training data until the downloadable files, authorship, collection method, label definitions, geography, dates, missingness and licence have been checked.

## Add datasets for automated analysis

Put approved tabular CSV or JSON files under `data/datasets/` on the backend. Do not put raw datasets in Git. The scanner currently recognises common column names for:

- Crop and disease labels
- Observation date and location
- Temperature, humidity and rainfall
- Soil pH, moisture, type, nitrogen, phosphorus and potassium

The scanner inspects files and reports fields it can identify. It does not automatically combine separate datasets. A valid spatial/time join must be designed and checked first.

Set `CROP_DISEASE_DATASET_DIR` if the dataset directory is outside the default `data/datasets` path.


### Dataset separation and evidence policy

AgroMind keeps four independent data lanes. They must not be concatenated or
treated as interchangeable:

1. **Vision training/validation:** PlantVillage is the existing benchmark;
   the official ICAR-IASRI rice-and-maize field-image dataset is the preferred
   India-relevant external validation candidate. PlantDoc may be used only as
   a secondary external benchmark after label and image-rights review.
2. **Context only:** PlantExpertVQA knowledge cards are loaded separately by
   `load_context_documents()`. They may help identify candidate symptoms or
   questions. They are not authoritative evidence, do not authorize treatment,
   and are never included in `retrieve_evidence()`.
3. **Evidence retrieval:** only individually reviewed records in
   `data/knowledge_base/agricultural_guidance.json` are searchable. Prioritize
   ICAR/ICAR institute, NIPHM, state agricultural university and CABI
   Plantwise/PMDG source documents. FAO is used for general IPM principles,
   not crop-specific prescriptions. Every record must preserve publisher,
   original URL, crop, disease, region, publication/retrieval date, review
   status and treatment-authorization scope.
4. **Weather/soil context:** keep these as independent, geospatially and
   temporally keyed datasets. Never join them to disease labels unless location,
   collection date/time and units are available and validated.

CABI's PMDG API is authenticated and access is scoped to the API key; do not
assume it is an unrestricted public bulk dataset. If no authorized CABI access
is configured, use only individually accessible and rights-reviewed CABI
factsheets. See the [CABI PMDG API documentation](https://docs-aws.cabi.org/pmdg/).

The ICAR-IASRI rice/maize image dataset is described as real-field, expert-
annotated data under the ICAR Data Use License. It is a vision dataset, not a
treatment-evidence corpus. Download and inspect the actual archive and terms
before reporting it as integrated:
https://aikosh.indiaai.gov.in/home/datasets/details/crop_disease_and_insect_pest_image_dataset_for_rice_and_maize.html

**No cross-dataset label merging, pseudo-ground-truth creation, or treatment
recommendation by similarity alone.** A crop/disease treatment claim requires
a reviewed, region-appropriate authoritative source and human review where
the source does not authorize a precise recommendation.

### Bootstrap the public research assets

Install the project requirements, then run from the repository root:

```powershell
python scripts/bootstrap_public_datasets.py --cards-only
```

This downloads the PlantExpertVQA Disease Knowledge Base into
`data/knowledge_base/plantexpertvqa_all_cards.jsonl`, the exact path read by
the evidence retrieval service. The downloader verifies that every non-empty
line is valid JSON and prints the card count and SHA-256 checksum. PlantExpertVQA
cards are retained as research context only; they do **not** authorize treatment.

To also install a small, labelled image sample for the Vision Agent:

```powershell
python scripts/bootstrap_public_datasets.py --include-plantvillage-images --image-limit 24
```

This uses the existing PlantVillage exporter, preserves its official test split,
and copies at most 24 test images into `data/image_datasets/`. The upstream
archive is large and this step can take time and disk space. Do not use
PlantExpertVQA images with the PlantVillage classifier: the label spaces differ.

**Important deployment limitation:** dataset files are intentionally excluded
from Git. Render's current free service has no persistent disk, so files placed
in a local checkout do not automatically appear in the deployed service. The
four-agent image run also requires the matching ONNX/Keras model and
`class_names.json`; the repository currently does not contain those weights.
The bootstrap command prepares verifiable local assets but does not claim that
production inference is enabled. Deploying data-backed inference requires a
durable external artifact location or persistent storage and the matching model
artifacts configured on Render.

## API

- `GET /health` — service health
- `GET /workflow/status` — current automated workflow status
- `GET /datasets` — inspect installed CSV/JSON files
- `GET /datasets/registry` — planned and existing source register
- `POST /datasets/analyse` — descriptive crop/disease summary
- `POST /workflow/run` — run ingestion, reasoning, treatment-safety and monitoring-readiness stages
- `GET /docs` — interactive API documentation

The old image-upload diagnosis route and NASA POWER weather endpoint are no longer part of the new API design.

## Local setup

Use Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
uvicorn crop_disease.api:app --reload
```

Open http://127.0.0.1:8000/ for the dashboard or http://127.0.0.1:8000/docs for the API.

## Evaluation and safety

- Use leakage-safe splits grouped by farm, plot, time or source where appropriate.
- Report macro-F1, per-class recall, confusion matrix, class support and calibration—not accuracy alone.
- Keep external evaluation separate from training.
- Never describe a model score as a disease probability unless calibrated and validated.
- Treatment guidance must be crop-, disease- and region-specific, sourced, and reviewed by a qualified person.
- Monitoring must use linked observations with valid dates and identifiers. It must not infer improvement from unrelated records.
- Dataset licences are separate from the MIT licence for this repository. Preserve attribution and follow each source's terms.

## Repository structure

```text
src/crop_disease/
  agents/                 # Existing specialist agent modules
  services/dataset_catalog.py
  api.py
  workflow.py             # Automated dataset LangGraph workflow
data/datasets/registry.json
web/                      # Simple, muted dashboard for Vercel
tests/                    # API and workflow tests
docs/                     # Dataset and methodology documentation
```

## Previous image-model research

The repository retains the PlantVillage MobileNetV2 experiment and ETH wheat manifest/provenance utilities as separate research assets. They are not the primary user workflow in the current automated dataset direction. See `docs/model-card-mobilenetv2.md` and `docs/eth-wheat-dataset-integration.md`.

## License

Project source code: MIT. Dataset terms and licences remain separate.


## Deployment status (8 December 2026)

- Dashboard: https://agromultiagent.vercel.app
- API: https://agromultiagent.onrender.com
- API health endpoint: https://agromultiagent.onrender.com/health
- API documentation: https://agromultiagent.onrender.com/docs
- The current `main` commit is deployed to Vercel and Render. GitHub Actions Python tests passed for commit `a1af598e3210fe65416c9a065a579bf8aa3e631b`.
- This is a live research prototype, not a completed field-ready diagnostic service. The repository currently has class labels and evaluation metadata but no trained `.keras` or `.onnx` weights. The backend image dataset directory has no image files, and external PlantDoc / ETH wheat evaluation data and the PlantExpertVQA knowledge-card artifact are not installed. Therefore, the four-agent pipeline is deployed, but real image inference and full evidence-backed field evaluation remain blocked until those artifacts are supplied and verified.
