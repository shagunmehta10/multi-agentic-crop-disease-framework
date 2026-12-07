# System architecture

## Agent responsibilities
1. **Vision Agent** — receives a leaf image; the planned CNN/transfer-learning model predicts a supported crop-health class and returns confidence. Severity estimation is separate and must be validated.
2. **Reasoning Agent** — combines validated diagnosis with crop, growth-stage, location, weather, and prior observations. It retrieves supporting agricultural evidence (RAG).
3. **Treatment Agent** — drafts treatment, prevention, and follow-up options from retrieved sources. It must avoid unsupported pesticide dosages and flag cases needing expert review.
4. **Monitoring Agent** — compares follow-up images/observations. Worsening or uncertain outcomes should trigger reassessment.

## Orchestration
LangGraph owns shared typed state and node transitions. The graph stops after Vision when no validated diagnosis exists, preventing downstream agents from inventing a diagnosis or treatment plan.

## Environmental context
The weather endpoint retrieves NASA POWER daily temperature (T2M), relative humidity (RH2M), precipitation (PRECTOTCORR), and wind speed (WS2M) for explicitly supplied coordinates and dates. It is not joined to PlantVillage/PlantDoc images as if those images contained GPS coordinates or capture dates.

## Evaluation
- Vision: per-class precision, recall, F1, confusion matrix, and external PlantDoc evaluation.
- Recommendations: evidence traceability, expert review, safety checks, and relevance.
- Monitoring: progression agreement on the wheat sequence dataset, with its crop-specific limitation clearly reported.
- Workflow: node routing, missing-input handling, and API tests.


## Image inference API

`POST /diagnose` accepts a JPG, PNG, or WebP leaf image (maximum 10 MB) plus optional crop name, growth stage, location, and observation date. The API checks the declared media type, extension, file size, and image bytes before passing a temporary file to the LangGraph workflow. The temporary file is removed after the workflow returns. Until a trained model and matching class-name file exist, the Vision Agent returns a model-not-configured state and downstream reasoning/treatment is not run.

The API's weather endpoint remains separate: callers must supply coordinates and dates explicitly. Weather observations are not inferred from the leaf image.
