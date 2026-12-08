# AgroMultiAgent methodology (plain-English version)

## Project purpose

AgroMultiAgent is a research prototype for analysing crop-disease images that are already stored in approved datasets. It combines image classification, agricultural knowledge retrieval, a treatment-safety check, and follow-up monitoring. It is not an autonomous agronomist and must not be used as the sole basis for pesticide or crop-management decisions.

The current dashboard is dataset-first. It does not provide browser image upload or call the NASA POWER weather API.

## Research problem

A leaf-image classifier can suggest a likely class, but an image label alone is not enough for a safe crop-health decision. A useful system also needs crop and disease context, traceable agricultural sources, treatment authorization checks, and dated observations from the same case. Results from controlled images may not transfer to real farms.

## Objectives

1. Process images from approved, locally available datasets.
2. Generate a research prediction with the MobileNetV2 Vision Agent.
3. Retrieve relevant crop and disease context with source provenance.
4. Independently block treatment guidance unless strict evidence checks pass.
5. Record dated follow-up observations and request reassessment when worsening is reported.
6. Evaluate the baseline on external datasets without mixing test data into training.
7. Preserve case history and explain limitations in every report.

## Four-agent workflow

The LangGraph workflow passes one shared case state between specialist agents.

### 1. Vision Agent

The Vision Agent reads an image already present in the configured image dataset directory. It converts the image to RGB, resizes it to 224 × 224 pixels, applies MobileNetV2 preprocessing, and runs either an ONNX or Keras model. The predicted class and maximum softmax score are returned.

A score is not a calibrated disease probability. The existing model is a PlantVillage baseline with 38 classes; it is not an all-crop or field-validated detector. Missing model files, invalid outputs, low confidence, and crop mismatches stop downstream diagnosis processing.

### 2. Reasoning Agent

The Reasoning Agent uses the predicted crop and disease to retrieve relevant records from the local agricultural knowledge base. The default backend is TF-IDF lexical retrieval. Chroma is optional and must be installed and explicitly selected.

Retrieved records retain source identifiers, title, publisher, URL, scope, and review metadata. PlantExpertVQA cards may add structured background context. They are not automatically trusted treatment instructions and do not independently authorize treatment.

### 3. Treatment Agent

The Treatment Agent is a separate safety gate. It checks that the evidence is disease-specific, exactly matches the predicted crop and disease, has a valid source URL and publisher, has been reviewed in full text, and explicitly authorizes the limited guidance type.

If the checks fail, treatment is marked blocked and the reason is recorded. If they pass, only approved cultural guidance may be shown for expert review. The system does not generate pesticide product choices, chemical rates, or spray schedules.

### 4. Monitoring Agent

Monitoring is independent of treatment authorization. It records that a follow-up is awaited even when treatment is blocked. A follow-up must have a valid date later than the baseline date and an explicit reported trend: improving, stable, worsening, or uncertain.

A worsening report can trigger one bounded return to Reasoning and Treatment using the shared case context. The trend is user-reported; the current system does not automatically compare follow-up images or prove disease progression or treatment effectiveness.

## Shared case context and reporting

The shared state can carry the dataset image path, source record, crop, growth stage, location, observation date, image-quality details, prediction, retrieved evidence, treatment history, follow-up, and retry count. The report keeps evidence, treatment status, and monitoring status separate. Reports identify model predictions as research outputs and retain source links.

## Dataset plan and evidence

- **PlantVillage:** existing 38-class image-model baseline. Its held-out score is limited to that dataset split and is not field accuracy.
- **PlantDoc:** planned external image evaluation. Download the actual release, inspect its labels, review the class mapping, and run the evaluator before reporting external metrics.
- **ETH Zurich wheat sequences:** planned wheat-specific monitoring research. Download the official release, preserve licence and provenance, build a manifest, inspect aligned masks visually, and only then run paired measurements.
- **PlantExpertVQA:** structured disease knowledge cards for retrieval context. Download the JSONL cards, check the count and checksum manifest, and retain the no-treatment-authorization rule.
- **Crop Disease Q&A (IXR):** optional supplementary context. Check record quality and original-source references.
- **CABI, ICAR and FAO:** use relevant current publications as references. Confirm local applicability, publication date, and reuse permissions for each source.

A source registry records its role and verification status. A dataset is not considered ready merely because it appears in the registry. Actual files, metadata, provenance, label definitions, geography, dates, missing values, and licence must be checked. Unrelated tabular datasets must not be joined without valid spatial and temporal keys.

## Model and evaluation method

The training entry point uses an ImageNet-pretrained MobileNetV2 backbone and a task-specific classification head. It expects separate train, validation, and test directories. The upstream test split is kept held out; validation is separated from training data by leaf grouping. The training script records metrics and experiment metadata.

Report class support, per-class precision/recall/F1, macro-F1, confusion matrix, and dataset fingerprint. External evaluation must use a reviewed label mapping. PlantDoc results are not comparable to PlantVillage results without explaining differences in taxonomy and data conditions. Wheat mask-area measurements are not a validated disease-severity scale.

## API and user interface

The backend exposes health, workflow status, dataset registry/catalogue, dataset analysis, image discovery, bounded batch processing, and case-history endpoints. The dashboard presents dataset information and agent outcomes. Large datasets and model weights should be stored outside Git and mounted or downloaded from a controlled artifact location.

## Reproducibility and safety

1. Record the source URL, dataset release/version, licence, checksum, file counts, and class mapping.
2. Keep raw datasets and trained model weights out of source control.
3. Keep training, validation, and test data separated.
4. Inspect external label mappings and representative images/masks.
5. Do not describe uncalibrated softmax output as disease probability.
6. Do not issue treatment advice from retrieved context alone.
7. Keep expert review and local agricultural guidance in the decision process.
8. Preserve a record of failures, excluded files, and limitations.

## Current limitations and work still required

The source repository does not contain the trained Keras or ONNX model weights. A real batch inference run requires the model artifact and its matching ordered class-name file. The PlantExpertVQA cards must be downloaded into the configured backend environment. PlantDoc and ETH wheat evaluations require their real datasets and a completed evaluation run. A full end-to-end test with real images, model weights, knowledge cards, database persistence, and frontend integration remains necessary.

The plain-English methodology is maintained in this Markdown file. A DOCX companion can be generated from this content for project documentation.

## Deployment record (8 December 2026)

The current `main` commit (`a1af598e3210fe65416c9a065a579bf8aa3e631b`) is deployed:

- Dashboard: https://agromultiagent.vercel.app
- Backend API: https://agromultiagent.onrender.com
- Health endpoint: https://agromultiagent.onrender.com/health
- API documentation: https://agromultiagent.onrender.com/docs

The Vercel production deployment is READY. The Render backend build and deploy completed successfully and the service is LIVE. Render application logs confirm successful API health and dataset/workflow-status requests (HTTP 200). The GitHub Actions Python test job also passed for this commit.

This confirms that the web dashboard and API are deployed, not that real model inference is complete. The repository currently contains class labels and evaluation metadata but no trained `.keras` or `.onnx` model weights. The backend image dataset folder contains only its README, not actual image samples. PlantExpertVQA cards, PlantDoc evaluation files and ETH wheat sequence data are not installed in the deployed service. Consequently, real image-batch inference, retrieval-grounded field evaluation and end-to-end real-data validation remain pending. Do not present the prototype as field-validated or as a source of autonomous pesticide advice.
