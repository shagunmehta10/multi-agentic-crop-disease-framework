# Runtime data storage

Large datasets, exported images, model artifacts, and database files are runtime assets. Do not commit them to Git.

## Active prediction images

The production Vision Agent reads only images listed in `data/image_datasets/dataset_manifest.json`. The manifest must identify the approved PlantVillage-derived dataset revision, held-out test split, exact model class names, and selected image paths.

Images placed in the directory without a valid manifest are ignored. Images in unknown class folders or not listed by the manifest are never passed to the prediction model.

The API provisions a small held-out smoke-test sample when the directory is empty and matching model artifacts are available. The sample is not an independent accuracy evaluation.

## Agricultural evidence

Reviewed, traceable agricultural source records live in `data/knowledge_base/agricultural_guidance.json`. ICAR and CABI are evidence publishers, not prediction datasets. Every treatment decision remains subject to exact crop/disease matching and the independent safety gate.

## Not used for prediction

CSV/JSON catalog scanning is descriptive only. Weather feeds, soil records, PlantDoc, ETH wheat sequences, PlantExpertVQA and IXR Crop Disease Q&A are not inputs to the current prediction workflow.
