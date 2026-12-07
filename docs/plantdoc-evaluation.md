# PlantDoc external evaluation

The PlantDoc evaluator uses the standardized COCO test split and a manually reviewed mapping from exact PlantDoc label names to the trained PlantVillage model's class names. It does not assume the two datasets share an identical taxonomy.

## Required inputs

- Standardized PlantDoc directory containing:
  - \`annotations/plant_diseases_instances_test.json\`
  - \`plant_diseases/labelmap.json\`
  - image files in the referenced paths or \`plant_diseases/images/\`
- A locally trained Keras MobileNetV2 model.
- The exact ordered class-name JSON used during training.
- A reviewed mapping JSON. Do not map labels solely because their names look similar. Confirm crop, disease, and healthy/unknown semantics; leave ambiguous labels unmapped.

Example mapping structure (illustrative only; not a validated mapping):

\`\`\`json
{
  "PlantDoc exact source label": "exact_model_class_name"
}
\`\`\`

The mapping must be edited to reflect actual labels in the downloaded PlantDoc labelmap and the model's class list. The CLI rejects mapping sources not present in PlantDoc and targets not present in the model class list.

## Run on Windows PowerShell

Use the repository's Python 3.12 environment. TensorFlow must be installed in the environment used for model training.

\`\`\`powershell
.\.venv\Scripts\Activate.ps1
python scripts/evaluate_plantdoc.py --plantdoc-root "D:\datasets\PlantDoc" --model "models\plant_disease_mobilenetv2.keras" --class-names "models\class_names.json" --mapping "configs\plantdoc_class_mapping.json" --output "reports\plantdoc_evaluation.json"
\`\`\`

The core evaluation service has no TensorFlow or scikit-learn import requirement, so COCO loading, path validation, mapping validation, preprocessing, and metric calculations are unit-tested in the standard CI environment. TensorFlow is imported only by the CLI when loading the trained model.

## Metrics and exclusions

The report includes accuracy, per-class precision/recall/F1/support, macro precision/recall/F1 over classes with at least one ground-truth example in the mapped subset, weighted metrics, confusion matrix and its class order. It records counts of mapped source labels and skipped images.

Images with zero or multiple distinct annotation categories are excluded. Unmapped labels, missing/unsafe paths, unreadable images, and invalid model outputs are counted separately. The model receives RGB 224x224 images with MobileNetV2 preprocessing (pixel values mapped to [-1, 1]).

## Interpretation and limitations

- This is external-domain evaluation only for the explicitly mapped, single-label subset; it is not a complete PlantDoc benchmark score.
- The PlantDoc taxonomy differs from PlantVillage. Mapping decisions must be reviewed and preserved with the report.
- The macro average excludes classes with zero ground-truth support in the evaluated subset; inspect per-class support before interpreting it.
- The score is not directly comparable to PlantVillage test accuracy.
- PlantDoc image sources and annotation quality may vary. Check dataset terms and image-level rights before redistribution.
- The pipeline evaluates image classification only. It does not evaluate segmentation, severity, disease progression, or treatment effects.
- A checksum identifies file bytes; it does not prove source authenticity, annotation validity, or scientific correctness.
- A valid external evaluation requires an actually trained model, the actual PlantDoc release, and a reviewed mapping. CI uses synthetic fixtures and does not report model performance.
