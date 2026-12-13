# AgroMultiAgent — Automated Crop Disease Intelligence

AgroMultiAgent is a research prototype that predicts crop-disease classes from the approved PlantVillage image dataset, retrieves reviewed agricultural evidence, and applies a conservative treatment-safety gate. The current workflow is **dataset-driven automation**: the dashboard processes approved images already stored in the backend dataset directory; it does not require a new image upload for each run.

 > **Research status:** The PlantVillage MobileNetV2 baseline previously achieved 94.67% accuracy on its held-out PlantVillage test split. This is not field accuracy. The current classifier is limited to the 38 PlantVillage classes and must not be described as a validated all-crop or field-ready diagnostic system.

## Current architecture

```text
Approved PlantVillage image dataset
              |
         Vision Agent
     MobileNetV2 classifier
              |
     crop + disease prediction
              |
       Reasoning Agent
   reviewed agricultural evidence
              |
       Treatment Agent
    independent safety gate
              |
       Dashboard + case history
```

The current LangGraph workflow runs three stages: Vision → Evidence/Reasoning → Treatment safety. The Monitoring Agent is intentionally deferred. It does not infer missing soil/weather values, join unrelated records, generate pesticide dosages, or claim treatment effectiveness.

## Active dataset and evidence sources

The active prediction pipeline uses **PlantVillage** only. The existing MobileNetV2 classifier was trained on the PlantVillage color configuration with 38 classes. It is the only image dataset currently registered for prediction.

ICAR and CABI are retained as **agricultural evidence references**, not prediction or model-training datasets. The Reasoning and Treatment agents can use individually reviewed source records from `data/knowledge_base/agricultural_guidance.json`. A registry entry does not mean that a source has been downloaded or that it authorizes a treatment.

The following candidates are intentionally excluded from the active pipeline: PlantDoc, ETH wheat time-series, the unverified Zenodo soil/weather candidate, government data portals that do not identify a specific dataset, PlantExpertVQA, IXR Crop Disease Q&A, ICAR rice/maize images not mapped to the current classifier, and weather/soil feeds. They can be reconsidered only after a separate validation and integration review.

## Optional descriptive tabular catalogue (not used for prediction)

Optional CSV/JSON files may be placed under `data/datasets/` for descriptive catalogue reports only. They are not model inputs and do not affect image predictions. Do not put raw datasets in Git. The scanner recognises common column names for:

- Crop and disease labels
- Observation date and location
- Temperature, humidity and rainfall
- Soil pH, moisture, type, nitrogen, phosphorus and potassium

The CSV/JSON scanner is a separate descriptive catalogue only; it does not train the classifier, select a prediction model, or feed weather/soil values into disease prediction. It does not automatically combine separate datasets.

Set `CROP_DISEASE_DATASET_DIR` only if the descriptive catalogue directory is outside the default `data/datasets` path.


### Dataset separation and evidence policy

1. **Prediction:** PlantVillage supplies the image classes used by the current MobileNetV2 model. Do not feed images from other datasets into this model unless their labels are explicitly mapped and a separate evaluation has passed.
2. **Treatment evidence:** only individually reviewed, traceable records in `data/knowledge_base/agricultural_guidance.json` may support disease-specific treatment review. Prioritize ICAR, NIPHM, state agricultural universities and rights-reviewed CABI Plantwise/PMDG documents. General IPM sources do not authorize crop-specific prescriptions.

No external weather API, context-only QA dataset, or unverified candidate dataset is loaded during prediction. No treatment recommendation is generated from dataset similarity alone.

### Bootstrap the prediction images

Install the project requirements and configure the matching model artifacts. Then run the same version-pinned PlantVillage-derived smoke-test bootstrap used by the API:

```powershell
python scripts/bootstrap_public_datasets.py --include-plantvillage-images --image-limit 24
```

The sample is taken only from the pinned `geraldmc/plantvillage-tiny` held-out test split and is filtered against the deployed model's exact `class_names.json`. Its manifest records dataset revision, split, class labels and approved file paths. It is for runtime smoke testing only, not independent model evaluation. The model itself was trained on the PlantVillage color configuration from `mohanty/PlantVillage`. Dataset files and model artifacts are not committed to Git; the Render Free filesystem is ephemeral, so the service may need to provision the small sample and model artifacts again after a restart.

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

## Model documentation

The active model's training, evaluation limits, and provenance are documented in `docs/vision-training.md` and `docs/model-card-mobilenetv2.md`. Inactive PlantDoc and ETH wheat evaluation guides were removed because their workflows and referenced scripts are not part of this repository's supported implementation.

## License

Project source code: MIT. Dataset terms and licences remain separate.


## Deployment status (13 December 2026)

- Dashboard: https://agromultiagent.vercel.app
- API: https://agromultiagent.onrender.com
- API health endpoint: https://agromultiagent.onrender.com/health
- API documentation: https://agromultiagent.onrender.com/docs
- The live Vercel/Render deployment still uses `main`. Dataset-only backend and dashboard fixes are being reviewed in PR #3 and have not been merged or deployed.
- Render's health-check path is configured as `/health`. Render is still configured to deploy `main`; the dataset-only backend fixes remain on `fix/backend-dataset-only` pending review and release.
- The `DATABASE_URL` and `CROP_DISEASE_MODEL_BASE_URL` variable names are configured on Render, but their secret values and live connectivity are not exposed to repository checks. Confirm PostgreSQL connectivity, ONNX/class-name availability, and image bootstrap through the workflow status and a controlled smoke test before production promotion.
- This is a live research prototype, not a completed field-ready diagnostic service. Model weights and runtime images are not committed to Git; the deployed service must retrieve its matching model artifacts and provision a manifest-approved smoke-test sample. External evaluation datasets are intentionally excluded from active prediction. The three-agent pipeline must not be described as field-validated.


## Presentation and production-readiness checklist

The current implementation is a **research/demo prototype**, not a production diagnostic service.

- Active workflow stages: Vision, Reasoning and Treatment. Monitoring is explicitly deferred because no verified follow-up observation workflow is active. Present it as a planned phase, not a running fourth agent.
- The tabular catalogue under `data/datasets` is descriptive only. An empty CSV/JSON catalogue does not mean the PlantVillage image sample is absent; the approved image sample is bootstrapped when `POST /workflow/run` is first called, provided the model artifacts and dataset host are reachable.
- `GET /workflow/status` reports local artifact presence and database connectivity. It does not prove a successful ONNX inference or persistence across a service restart. Run a controlled smoke test before claiming those capabilities are verified.
- The status response now includes `workflow_ready` and `workflow_blockers`. It marks the pipeline ready only when approved images, model artifacts/class mapping, and the database are available. The model check is explicitly a file-presence/class-mapping check, not an inference test.
- A malformed image-dataset manifest is rejected safely. If case-history storage is unavailable, the batch returns `database_unavailable` without processing images or creating unsaved reports.
- The hosted API currently has public endpoints and no user authentication/authorization. Do not store or expose personal farmer records on this demo deployment. Add identity, per-user case authorization, request throttling and audit logging before a public production launch.
- Render is configured to deploy `main`, while the dataset-only fixes are on `fix/backend-dataset-only`. The Render Free filesystem is ephemeral. Verify the deployed branch, PostgreSQL connection, model download and image bootstrap before promoting.
- Production promotion is intentionally blocked until a successful end-to-end smoke test, database persistence check, and security review are complete.

For a presentation, demonstrate the three active stages and clearly state the dataset, model, evidence and field-validation limitations. Do not describe the current model as field-validated or the Monitoring Agent as active.
