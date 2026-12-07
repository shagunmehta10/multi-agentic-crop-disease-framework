# Multi-Agentic Crop Disease Framework

An AI-driven decision-support prototype for early crop disease detection, environmental reasoning, personalized treatment recommendations, and disease progression monitoring.

> **Project status:** research prototype. The repository now includes a simple web dashboard served by FastAPI, SQLite case history, a MobileNetV2 inference path, four LangGraph agents, TF-IDF source retrieval, NASA POWER weather access, and follow-up monitoring utilities. A MobileNetV2 model was trained on PlantVillage (38 classes) and achieved 94.67% accuracy on its held-out PlantVillage test split. The model weights are local-only and excluded from Git; add the trained `.keras` file to the deployment environment before expecting live image predictions. PlantVillage is controlled-image data, so field performance is not established. The small knowledge base does not authorize pesticide prescriptions. Do not treat predictions or outputs as validated agricultural advice.

## Objectives

1. Classify crop-leaf diseases from images using a transfer-learning vision model.
2. Combine the diagnosis with crop, growth-stage, location, and environmental context.
3. Retrieve relevant agricultural guidance and prepare a treatment plan for review.
4. Compare follow-up observations and images to monitor disease progression.

## Architecture

```text
Leaf image + crop/context details
              |
         Vision Agent
      class + confidence
              |
        Reasoning Agent <--- NASA POWER weather context
              |
        Treatment Agent <--- Agricultural knowledge (RAG)
              |
       Monitoring Agent <--- Follow-up image/observations
              |
     Expert review gate + source trace
              |
       Monitoring Agent <--- dated follow-up
              |
   Worsening/uncertain? -> expert reassessment
```

LangGraph coordinates the agents and shared workflow state. The vision model uses TensorFlow/Keras MobileNetV2; the API uses FastAPI. Evidence retrieval ranks curated JSON source records using scikit-learn TF-IDF vectors and cosine similarity. This is sparse lexical retrieval, not a dense embedding model or a comprehensive semantic RAG system.

## Planned datasets and data boundaries

| Source | Intended use |
|---|---|
| [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) | Training across 14 crop species and 38 classes |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | External evaluation on natural-background images |
| [Wheat progression dataset](https://doi.org/10.3929/ethz-b-000739194) | Sequence-based monitoring experiment for wheat |
| [NASA POWER](https://power.larc.nasa.gov/docs/services/api/temporal/daily/) | Weather context for a user-supplied location and date range |

PlantVillage and PlantDoc do not provide reliable per-image GPS and capture dates for joining weather records. Weather context must therefore come from user input or dataset records that explicitly provide it. The wheat progression dataset is wheat-specific; it does not establish progression coverage for all crop classes.

Dataset files are not committed to this repository. See [data/README.md](data/README.md) and [docs/dataset-sources.md](docs/dataset-sources.md) for acquisition and attribution notes.

## Quick start

Use Python 3.12 in a virtual environment (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn crop_disease.api:app --reload
```

Open http://127.0.0.1:8000/ for the dashboard or http://127.0.0.1:8000/docs for the API reference.

The dashboard is served at `/`. It supports leaf-image upload, optional crop and location context, a structured agent report, and saved case history. The API also exposes health, workflow status, NASA POWER weather retrieval, `POST /diagnose`, `GET /cases`, `GET /cases/{case_id}`, and the experimental paired symptom-mask measurement endpoint. Diagnosis uploads accept JPG, PNG, and WebP up to 10 MB. SQLite records are stored locally at `data/crop_disease.db` by default; set `CROP_DISEASE_DB_PATH` to use a persistent deployment volume. Set `CROP_DISEASE_MODEL_PATH` and `CROP_DISEASE_CLASS_NAMES_PATH` when model files are stored outside the repository.

## Repository layout

```text
src/crop_disease/
  agents/       # Vision, reasoning, treatment, monitoring agents
  api.py        # FastAPI application
  state.py      # Shared LangGraph state
  workflow.py   # Agent orchestration
data/           # Dataset instructions; raw data stays out of Git
docs/           # Architecture and dataset documentation
tests/          # Automated tests
```

The ETH-specific candidate manifest builder is available at `scripts/build_eth_wheat_manifest.py`, backed by `crop_disease.services.eth_wheat_manifest`. It follows the upstream SYMPATHIQUE-Wheat sequence-ID filename convention and date-folder layout, performs exact-stem joins to a user-selected aligned-mask directory, and declares the ETH six-class mask encoding. The evaluator groups classes 1-4 as segmentation foreground and excludes point classes 5-6 from area measurements. It writes a candidate inventory and keeps alignment confirmation false unless the operator explicitly attests to mask provenance. Run `scripts/audit_eth_wheat_dataset.py` on the generated manifest before paired evaluation; `scripts/eth_wheat_provenance.py create` records SHA-256 checksums for the manifest and all referenced images/masks, and its `verify` command detects subsequent file changes; it reports file integrity, dimensions, sequence/date structure, alignment-attestation counts, and mask-intensity histograms without modifying source data. `scripts/visualize_eth_wheat_masks.py` generates original/mask/overlay contact sheets and a JSON index for human review before interpreting paired measurements. See [docs/eth-wheat-dataset-integration.md](docs/eth-wheat-dataset-integration.md). The real dataset has not been downloaded or evaluated by CI; actual counts and mask semantics still require local dataset inspection.

## Reproducible wheat-sequence evaluation

A manifest-driven evaluation workflow is available at `scripts/evaluate_wheat_sequences.py`. It validates explicit sequence IDs, ISO observation dates, image/mask paths, curator alignment confirmation, image readability, per-observation dimensions, and declared binary or ETH six-class mask encoding. It compares adjacent dated observations within each sequence and records excluded rows/sequences with reasons. The manifest schema, command, and interpretation limits are documented in [docs/wheat-sequence-evaluation.md](docs/wheat-sequence-evaluation.md).

This workflow is an evaluation utility, not a validated disease-progression model. Alignment is accepted as curator-supplied metadata and is not independently verified. Real wheat-sequence evaluation remains pending until a licensed dataset copy and reviewed manifest are supplied.

## Follow-up image measurement experiment

`POST /monitor/compare-aligned-masks` accepts baseline and follow-up leaf images plus corresponding binary symptom masks, dates, a sequence identifier, and an explicit alignment confirmation. It reports foreground mask area and its change in percentage points. This is a measurement utility only: it does not generate masks, diagnose disease, estimate validated severity, or infer treatment effectiveness. Use it only with images from the same leaf sequence that have been geometrically aligned and consistently segmented. The experiment is intended to support the wheat sequence research path; it does not imply all-crop progression coverage.

## Safety and limitations

- This is a research/educational decision-support prototype, not a substitute for local agricultural extension services.
- Recommendations must be grounded in verified, crop- and region-appropriate sources and reviewed before use.
- The classifier must be evaluated on external field images; PlantVillage test accuracy alone is not evidence of field performance.
- Low-confidence or unsupported cases should be flagged for human review.

## License

The project code is released under the MIT License. Dataset licences and terms are separate and must be followed independently.

## Evidence retrieval and recommendation safeguards

The prototype includes a local JSON knowledge base and TF-IDF cosine-similarity retrieval. Each record carries a publisher, source URL, region, source type, and scope. General integrated-pest-management guidance is distinguished from crop/disease-specific evidence. General guidance cannot unlock a disease-specific treatment recommendation.

The current records include general FAO IPM context, an ICAR-NRIIPM Haryana extension-resource index, an ICAR article on potato late blight, and an ICAR article on tomato early blight. The NRIIPM index is a directory, not itself a disease-specific treatment source. The two disease-specific ICAR records are currently abstract-level summaries; they do not contain verified local pesticide prescriptions and are marked as not authorizing treatment. They are useful for retrieval demonstrations, not sufficient evidence for a field prescription.

The treatment agent rechecks source provenance and exact crop/disease matching, then requires expert review. It does not generate pesticide rates or chemical prescriptions. Expand and review the knowledge base using current Punjab agricultural university/KVK/ICAR publications before describing it as locally comprehensive.

The retrieval layer is sparse lexical TF-IDF, not dense semantic embeddings. Relevance must be evaluated against expert-labelled queries before it is described as a validated RAG system.


## PlantDoc external evaluation

The PlantDoc evaluation pipeline is implemented at `scripts/evaluate_plantdoc.py` with dependency-light metric and data-validation logic in `crop_disease.services.plantdoc_evaluation`. It requires a trained MobileNetV2 model, the exact training class-name order, and an explicitly reviewed mapping from PlantDoc source labels to model classes. It reports per-class precision/recall/F1, supported-class macro-F1, weighted metrics, confusion matrix, exclusions, and input checksums. See [docs/plantdoc-evaluation.md](docs/plantdoc-evaluation.md). The standard CI tests use synthetic fixtures; they do not download PlantDoc, train a model, or establish external-domain accuracy.


## Reproducible MobileNetV2 training

The PlantVillage training entry point is `scripts/train_vision.py`. It validates all three split folders and class directories, fixes Python/NumPy/TensorFlow seeds, requests deterministic TensorFlow operations where supported, saves the best validation-loss checkpoint, and writes training history plus per-class test metrics and a confusion matrix. Evaluation metadata includes a content-based SHA-256 fingerprint of exported images and checksums for the model, class list, dataset metadata, and training history. Install `requirements-ml.txt` separately from core dependencies. See [docs/vision-training.md](docs/vision-training.md). Training and external PlantDoc evaluation must be executed locally; passing CI tests does not mean a model was trained or evaluated.


Training validates the exported dataset metadata before fitting and generates a `training_curves.png` plot alongside the model, class list, CSV history and evaluation JSON. See [the training guide](docs/vision-training.md).


## Vision model status and responsible use

The MobileNetV2 model was trained locally on the PlantVillage color dataset (38 classes; 54,305 images across train/validation/test) and achieved 94.67% accuracy on the held-out PlantVillage test split. The model weights (`models/plant_disease_mobilenetv2.keras`) are intentionally excluded from Git due to file size; the exact class order is committed at `models/class_names.json`, and evaluation metrics are recorded in `models/evaluation_metrics.json`. Place the `.keras` file in the configured model path for inference. Its softmax output is an uncalibrated score, not a disease probability or severity measure. The PlantVillage test split is controlled-image data; field validation and external PlantDoc evaluation remain pending. Review [the model card](docs/model-card-mobilenetv2.md) before interpreting predictions.


## Structured diagnosis and evidence reports

Every terminal path through the LangGraph diagnosis workflow now attaches a versioned `case_report` object. It separates model predictions from confirmed diagnoses, exposes deduplicated source citations and exact crop/disease matching, records evidence and expert-review gate statuses, and labels weather and user-reported follow-up with their interpretation limits. See [the case-report contract](docs/case-report-schema.md). The report does not generate a prescription or claim validated disease progression.


## API upload validation

Both `POST /diagnose` and `POST /monitor/compare-aligned-masks` enforce a 10 MiB per-file limit, allow only JPG/JPEG, PNG, and WebP, require the MIME type to agree with the extension, verify the decoded image format, reject corrupt image payloads, and cap decoded dimensions at 25 megapixels. Malformed image bytes return HTTP 400, unsupported or mismatched formats return HTTP 415, and byte/pixel limits return HTTP 413. Invalid request metadata and measurement constraints return HTTP 422. The paired-mask endpoint applies image validation to all four uploads before comparing masks.

## Experiment provenance

MobileNetV2 training writes a unique UUID run manifest under `models/experiments/`, with dataset inventory and metadata fingerprints, class order, training parameters, environment versions, optional source revision, and SHA-256 checksums for generated artifacts. PlantDoc evaluation also writes a unique manifest under `reports/experiments/` that fingerprints the model, class names, reviewed mapping, source annotation files, and evaluation report. These manifests support traceability; they do not establish dataset authenticity or scientific validity.
