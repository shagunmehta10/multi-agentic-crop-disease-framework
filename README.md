# Multi-Agentic Crop Disease Framework

An AI-driven decision-support prototype for early crop disease detection, environmental reasoning, personalized treatment recommendations, and disease progression monitoring.

> **Project status:** research prototype under active development. The repository includes a MobileNetV2 training/inference path, image-upload API, LangGraph agents, a conservative local evidence-retrieval baseline, NASA POWER weather access, and user-reported follow-up triage. Model training, external validation, disease-specific source curation, and image-based progression analysis remain outstanding. Do not treat predictions or outputs as validated agricultural advice.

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
    disease + confidence + severity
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

LangGraph coordinates the agents and shared workflow state. The vision model uses TensorFlow/Keras MobileNetV2; the API uses FastAPI. A transparent keyword-retrieval baseline reads curated source records from JSON. Vector retrieval is not implemented yet.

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

Then open http://127.0.0.1:8000/docs.

The API exposes health, workflow status, NASA POWER weather retrieval, and a validated image-upload endpoint (`POST /diagnose`). The diagnosis endpoint accepts JPG, PNG, and WebP uploads up to 10 MB. It returns an explicit `vision_model_not_configured` status until the locally trained model and class-name file are present; it does not fabricate predictions. Open `/docs` to try the endpoints.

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

## Safety and limitations

- This is a research/educational decision-support prototype, not a substitute for local agricultural extension services.
- Recommendations must be grounded in verified, crop- and region-appropriate sources and reviewed before use.
- The classifier must be evaluated on external field images; PlantVillage test accuracy alone is not evidence of field performance.
- Low-confidence or unsupported cases should be flagged for human review.

## License

The project code is released under the MIT License. Dataset licences and terms are separate and must be followed independently.

## Evidence retrieval and recommendation safeguards

The prototype includes a small local JSON knowledge base and transparent keyword retrieval. Each record carries a publisher, source URL, region, source type, and scope. General integrated-pest-management guidance is explicitly distinguished from crop/disease-specific evidence. General guidance cannot unlock a disease-specific treatment recommendation.

The initial knowledge base contains general FAO IPM context and an ICAR-NRIIPM Haryana extension-resource index. The ICAR index is a directory of crop folders, not itself a disease-specific treatment source. Disease-specific recommendations remain blocked until the relevant publication is obtained, reviewed, and entered as a structured source record. Any treatment output requires expert review; the current treatment agent does not generate pesticide rates or chemical prescriptions.

The retrieval layer is a transparent baseline, not semantic/vector RAG yet. It should be evaluated for relevance and expanded with verified local extension publications before being described as a comprehensive agricultural knowledge system.
