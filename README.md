# AgroMultiAgent — Automated Crop Disease Intelligence

AgroMultiAgent is a research prototype that predicts crop-disease classes from the approved PlantVillage image dataset, retrieves reviewed agricultural evidence, and applies a conservative treatment-safety gate. The current workflow is **dataset-driven automation**: the dashboard processes approved images already stored in the backend dataset directory; it does not require a new image upload for each run.

> **Research status:** The project is being migrated from an image-upload-first prototype. The PlantVillage MobileNetV2 baseline previously achieved 94.67% accuracy on its held-out PlantVillage test split. This is not field accuracy. The current classifier is limited to the 38 PlantVillage classes and must not be described as a validated all-crop or field-ready diagnostic system.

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
       Dashboard + source history
```

The current LangGraph workflow runs three stages: Vision → Evidence/Reasoning → Treatment safety. The Monitoring Agent is intentionally deferred. It does not infer missing soil/weather values, join unrelated records, generate pesticide dosages, or claim treatment effectiveness.

## Active dataset and evidence sources

The active prediction pipeline uses **PlantVillage** only. The existing MobileNetV2 classifier was trained on the PlantVillage color configuration with 38 classes. It is the only image dataset currently registered for prediction.

ICAR and CABI are retained as **agricultural evidence references**, not prediction or model-training datasets. The Reasoning and Treatment agents can use individually reviewed source records from `data/knowledge_base/agricultural_guidance.json`. A registry entry does not mean that a source has been downloaded or that it authorizes a treatment.

The following candidates are intentionally excluded from the active pipeline: PlantDoc, ETH wheat time-series, the unverified Zenodo soil/weather candidate, government data portals that do not identify a specific dataset, PlantExpertVQA, IXR Crop Disease Q&A, ICAR rice/maize images not mapped to the current classifier, and weather/soil feeds. They can be reconsidered only after a separate validation and integration review.

## Add datasets for automated analysis

Put approved tabular CSV or JSON files under `data/datasets/` on the backend. Do not put raw datasets in Git. The scanner currently recognises common column names for:

- Crop and disease labels
- Observation date and location
- Temperature, humidity and rainfall
- Soil pH, moisture, type, nitrogen, phosphorus and potassium

The scanner inspects files and reports fields it can identify. It does not automatically combine separate datasets. A valid spatial/time join must be designed and checked first.

Set `CROP_DISEASE_DATASET_DIR` if the dataset directory is outside the default `data/datasets` path.


### Dataset separation and evidence policy

1. **Prediction:** PlantVillage supplies the image classes used by the current MobileNetV2 model. Do not feed images from other datasets into this model unless their labels are explicitly mapped and a separate evaluation has passed.
2. **Treatment evidence:** only individually reviewed, traceable records in `data/knowledge_base/agricultural_guidance.json` may support disease-specific treatment review. Prioritize ICAR, NIPHM, state agricultural universities and rights-reviewed CABI Plantwise/PMDG documents. General IPM sources do not authorize crop-specific prescriptions.

No external weather API, context-only QA dataset, or unverified candidate dataset is loaded during prediction. No treatment recommendation is generated from dataset similarity alone.

### Bootstrap the prediction images

Install the project requirements, then run the existing PlantVillage exporter and copy a small labelled test sample into the backend image directory:

```powershell
python scripts/bootstrap_public_datasets.py --include-plantvillage-images --image-limit 24
```

The sample is taken from the official color test split. The Vision Agent still requires the matching trained ONNX/Keras model and `class_names.json`. Dataset files and model artifacts are not committed to Git. Configure durable artifact storage for production; Render Free instances have ephemeral local filesystems.

## API

- `GET /health` — service health
- `GET /workflow/status` — current automated workflow status
- `GET /datasets` — inspect installed CSV/JSON files
- `GET /datasets/registry` — active prediction dataset and treatment evidence source register
- `POST /datasets/analyse` — descriptive crop/disease summary
- `POST /workflow/run` — run Vision, evidence/Reasoning and Treatment safety stages
- `GET /docs` — interactive API documentation

The image-upload diagnosis route and all external weather API routes are removed. Prediction uses the approved local PlantVillage image dataset only.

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
- This is a live research prototype, not a completed field-ready diagnostic service. The repository currently has class labels and evaluation metadata but no trained `.keras` or `.onnx` weights. The backend image dataset directory has no image files, and external evaluation datasets are intentionally excluded from the active prediction pipeline. Therefore, the three-agent pipeline is deployed, but real image inference and full evidence-backed field evaluation remain blocked until those artifacts are supplied and verified.
