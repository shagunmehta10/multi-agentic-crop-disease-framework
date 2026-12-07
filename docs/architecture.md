# System architecture

## Agent responsibilities

1. **Vision Agent** — receives a leaf image; the planned CNN/transfer-learning model predicts one of the supported crop-health classes and returns confidence. Severity estimation is a separate capability and must be validated before being reported.
2. **Reasoning Agent** — combines the validated diagnosis with crop, growth-stage, location, weather, and prior observations. It retrieves supporting agricultural evidence (RAG).
3. **Treatment Agent** — drafts treatment, prevention, and follow-up options from retrieved sources. It must avoid unsupported pesticide dosages and flag cases needing expert review.
4. **Monitoring Agent** — compares follow-up images/observations over time. Worsening or uncertain outcomes are routed back for reassessment.

## Orchestration

LangGraph owns the shared typed state and node transitions. The initial graph stops after Vision when there is no validated diagnosis. This is deliberate: downstream agents must not invent a diagnosis or treatment plan.

## Context and weather

NASA POWER weather is requested using a user-provided location and date range, or trusted sequence metadata. It is not joined to PlantVillage/PlantDoc images as if those images contained GPS coordinates or capture dates.

## Evaluation

- Vision: per-class precision, recall, F1, confusion matrix, and external PlantDoc evaluation.
- Recommendations: evidence traceability, expert review, safety checks, and relevance.
- Monitoring: progression agreement on the wheat sequence dataset, with its crop-specific limitation clearly reported.
- Workflow: node routing, missing-input handling, and API tests.
