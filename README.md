# AgroMind — Multi-Agentic Crop Disease Detection Framework

AgroMind is a dataset-driven research prototype for crop disease classification and evidence-based treatment safety review. It uses approved PlantVillage images, a MobileNetV2 classifier, agricultural evidence retrieval and a multi-agent workflow.

> **Research limitation:** The classifier supports the 38 PlantVillage classes. Performance on PlantVillage does not establish accuracy on real farm photographs. AgroMind is a research/demo prototype, not a field-validated diagnostic service.

## 1. Current system scope

- **Image source:** approved PlantVillage images already available in the backend dataset directory. The current dashboard workflow does not diagnose arbitrary farmer uploads.
- **Vision model:** MobileNetV2; ONNX Runtime is used for production inference when the ONNX artifact is available.
- **Evidence retrieval:** TF-IDF is the default retrieval method. Chroma is an optional backend only when configured and its optional dependencies are installed.
- **Treatment:** an independent safety gate checks evidence quality and authorization. The system does not generate pesticide dosages.
- **Weather:** no NASA POWER or other external weather API is used in the current dataset-only workflow.
- **Monitoring:** the Monitoring Agent phase is deferred. Reports may indicate monitoring is deferred; this is not an active automated follow-up pipeline.
- **Storage:** case reports and report-image bytes are stored through the database service. PostgreSQL is required for durable hosted storage; SQLite is intended for local development.

## 2. Architecture

```text
Approved PlantVillage image
          |
          v
   FastAPI backend (api.py)
          |
          v
 LangGraph Workflow Orchestrator
          |
          v
      Vision Agent
 MobileNetV2 / ONNX Runtime
          |
   crop + disease prediction
          |
          v
     Reasoning Agent <------ Retrieval service
          |                    (TF-IDF default;
          |                     Chroma optional)
          v
     Treatment Agent
   evidence + safety gate
          |
          v
    Reporting service
          |
          v
     Database service
   +-------------------+
   | case report       |
   | report image bytes|
   +-------------------+
          |
          v
   FastAPI case endpoints
          |
          v
    Web dashboard
```

### Workflow sequence

1. The API receives a workflow request.
2. The orchestrator discovers approved dataset images and checks which images already have saved reports.
3. The Vision Agent preprocesses an image and predicts one of the model's known classes.
4. The Reasoning Agent retrieves relevant agricultural records and evaluates whether the evidence matches the crop and disease.
5. The Treatment Agent independently checks diagnosis, source quality, review status and applicable authorization. It can block treatment guidance when checks are not satisfied.
6. The reporting logic assembles the results into a structured case report.
7. The database service saves the report and the image bytes.
8. The dashboard retrieves the report and its image through the API.

The shared workflow state carries image information, predictions, evidence, treatment decisions, status and report data between workflow stages. The orchestrator controls execution order and passes the updated state to the next stage.

## 3. Codebase guide

### Backend and orchestration

| File | Responsibility |
|---|---|
| `src/crop_disease/api.py` | FastAPI application and HTTP endpoints. Connects the dashboard to workflow, dataset and case-history services. |
| `src/crop_disease/workflow.py` | LangGraph orchestration, approved image discovery, batch selection, duplicate-processing checks, memory guard and report persistence. |
| `src/crop_disease/state.py` | Shared typed state used to pass data between workflow nodes. |
| `src/crop_disease/agents/vision.py` | Image preprocessing, model loading and crop-disease classification. |
| `src/crop_disease/agents/reasoning.py` | Evaluates the prediction and relevant agricultural evidence. |
| `src/crop_disease/agents/treatment.py` | Applies independent evidence and treatment-safety checks; blocks unsupported recommendations. |

### Backend services

| File | Responsibility |
|---|---|
| `src/crop_disease/services/database.py` | SQLite/PostgreSQL access and persistence for cases, report images, observations and feedback. |
| `src/crop_disease/services/dataset_catalog.py` | Inspects optional CSV/JSON datasets and their metadata/columns. |
| `src/crop_disease/services/image_dataset_bootstrap.py` | Prepares a small pinned PlantVillage-derived test sample when the approved image directory needs bootstrapping. |
| `src/crop_disease/services/retrieval.py` | Retrieves agricultural evidence; TF-IDF is the default and Chroma is optional. |
| `src/crop_disease/services/reporting.py` | Builds the structured report from workflow results. |
| `src/crop_disease/services/runtime_memory.py` | Reports process/container memory and supports the workflow memory guard. |
| `src/crop_disease/services/image_quality.py` | Calculates image-quality indicators such as dimensions, brightness, contrast and focus. It does not classify disease. |
| `src/crop_disease/services/training.py` | Validates training dataset structure and split/class consistency. |
| `src/crop_disease/services/experiment_tracking.py` | Records experiment metadata and artifact fingerprints. |

### Frontend

| File | Responsibility |
|---|---|
| `web/index.html` | Dashboard page structure and navigation. |
| `web/styles.css` | Layout, typography, colors, responsive styling and report presentation. |
| `web/app.js` | Calls the backend API, loads reports, handles dashboard interactions and requests report images. |

### Model and dataset scripts

| File | Responsibility |
|---|---|
| `scripts/download_plantvillage.py` | Downloads/exports PlantVillage data and creates the training, validation and test structure. |
| `scripts/train_vision.py` | Trains the MobileNetV2 image classifier. |
| `scripts/export_onnx.py` | Exports the trained model to ONNX and checks output consistency. |
| `scripts/smoke_test_onnx.py` | Exercises a real ONNX prediction through the active multi-agent workflow. |
| `scripts/bootstrap_public_datasets.py` | Provides the dataset bootstrap command used to prepare approved sample resources. |

### Configuration, data and tests

| Path | Responsibility |
|---|---|
| `requirements.txt` | Backend/runtime and test dependencies. |
| `requirements-ml.txt` | Additional model-training dependencies. |
| `requirements-rag.txt` | Optional retrieval dependencies. |
| `pyproject.toml` | Python project/package configuration. |
| `data/datasets/registry.json` | Dataset registry metadata; it does not itself choose model inputs. |
| `data/knowledge_base/agricultural_guidance.json` | Agricultural evidence records used by retrieval and safety checks. |
| `data/image_datasets/dataset_manifest.json` | Generated manifest recording approved sample-image provenance. |
| `tests/` | Unit and integration tests for API, agents, database, retrieval, reporting, image bootstrap and workflow. |
| `.github/workflows/tests.yml` | GitHub Actions pipeline: dependency installation, frontend syntax check, Python tests and ONNX workflow smoke test. |

## 4. Agents and responsibilities

| Agent | Input | Main work | Output |
|---|---|---|---|
| Vision | Approved leaf image | Preprocesses image and runs MobileNetV2/ONNX inference | Predicted class, crop/disease label and model score |
| Reasoning | Vision result | Retrieves and checks relevant agricultural evidence | Evidence status and reasoning summary |
| Treatment | Diagnosis and evidence | Independently checks source validity, review and authorization | Safe guidance status, or a blocked/review status |
| Monitoring | Future linked observations | **Deferred in current implementation** | No active automated progression result |

The currently active processing path is Vision → Reasoning → Treatment. Do not present Monitoring as an active fourth processing stage.

## 5. Dataset and evidence policy

### Prediction dataset

The active classifier is based on the PlantVillage color dataset and its 38 classes. The model's class mapping must match the dataset labels used by the trained model. The small `geraldmc/plantvillage-tiny` pinned sample used by bootstrap/smoke tests is a runtime test sample, not the full training dataset and not an independent evaluation dataset.

### Agricultural evidence

ICAR, CABI and other agricultural references are evidence sources only when represented by reviewed records in `data/knowledge_base/agricultural_guidance.json`. They are not image-training datasets. A registry entry or text-similarity match alone does not authorize a treatment recommendation.

### Optional tabular catalogue

Optional CSV/JSON files under `data/datasets/` are inspected for descriptive catalogue/reporting purposes. The catalogue does not automatically merge unrelated files, infer missing values or feed weather/soil values into image classification. It is separate from the PlantVillage image prediction pipeline.

No external weather API is used in the current workflow.

## 6. Image and case persistence

When a dataset image is processed, the workflow passes its image bytes to `save_case()`. The database service stores the report in the case-history table and the associated image bytes in `case_images`.

The image endpoint, `GET /cases/{case_id}/image`, first retrieves the saved bytes from the database. For older records without stored image bytes, it can attempt a restricted recovery from the approved local PlantVillage sample and persist the recovered bytes. Recovery can fail if the original approved image is no longer present or cannot be recreated. PostgreSQL is needed for persistence across hosted service restarts; Render's local filesystem is ephemeral.

## 7. API endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | Basic backend health check |
| `GET /workflow/status` | Reports workflow readiness and blockers |
| `GET /datasets` | Inspects the descriptive CSV/JSON catalogue |
| `GET /datasets/registry` | Returns dataset registry metadata |
| `GET /datasets/images` | Lists approved dataset images |
| `POST /datasets/analyse` | Runs descriptive dataset analysis |
| `POST /workflow/run` | Runs the dataset-driven workflow |
| `GET /cases` | Lists saved case reports |
| `GET /cases/{case_id}` | Retrieves one case report |
| `GET /cases/{case_id}/image` | Retrieves the report image |
| `GET /docs` | Interactive FastAPI documentation |

The exact request parameters and response schemas are documented by the running API's OpenAPI page.

## 8. Local setup

Use Python 3.12.

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\\src"
uvicorn crop_disease.api:app --reload
```

Open:

- Dashboard/API root: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Configure the database and model artifact environment variables using the deployment's secret manager or a local `.env` file. Never commit credentials, database URLs containing passwords, model-host tokens or private dataset files.

## 9. Tests and verification

Run the Python tests:

```powershell
$env:PYTHONPATH = "$PWD\\src"
python -m pytest -q
```

Check frontend JavaScript syntax:

```powershell
node --check web/app.js
```

The GitHub Actions workflow also runs `scripts/smoke_test_onnx.py` after the Python test suite passes. A successful health endpoint alone does not prove model inference, agent integration, PostgreSQL image persistence or dashboard image rendering. Verify those separately before claiming the complete system is working.

## 10. Model limitations and safety

- The 38-class PlantVillage model is not an all-crop classifier.
- PlantVillage test performance is not equivalent to field performance.
- A softmax score is not a calibrated disease probability unless calibration has been separately evaluated.
- Treatment guidance must be crop-, disease- and region-relevant, traceable and reviewed. The application must block unsupported guidance.
- Do not generate pesticide dosages or claim treatment effectiveness without authoritative, applicable evidence.
- Monitoring requires correctly linked follow-up observations and is deferred in this version.
- The demo API does not provide a complete farmer identity/access-control system. Do not store sensitive personal farmer records in a public deployment without authentication and per-user authorization.

## 11. Deployment

The frontend and backend are deployed separately. Configure the frontend's API base URL to point to the deployed FastAPI service. The backend requires a persistent PostgreSQL database for durable case and image storage, plus access to the matching model artifacts and approved dataset sample.

- Frontend: [AgroMind dashboard](https://aagromind.netlify.app/)
- Backend health: [Render API health](https://agromultiagent.onrender.com/health)
- API documentation: [FastAPI docs](https://agromultiagent.onrender.com/docs)

Deployment status can change independently of the source code. Confirm the deployed commit, database connectivity, model artifacts, workflow smoke test and report-image endpoint before a presentation or production release.

## 12. License

Project source code: MIT. Dataset licences and source-document terms are separate. Preserve dataset attribution and comply with the licence and usage conditions of every external dataset and evidence source.
