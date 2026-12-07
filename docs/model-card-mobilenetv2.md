# MobileNetV2 vision model card

## Model status

**Status: implementation complete; trained weights and empirical metrics pending local execution.**

This repository contains a reproducible training entry point for an ImageNet-pretrained MobileNetV2 backbone with a task-specific softmax classification head. No performance value is claimed by this card. Update this document only after reviewing the generated \`models/evaluation_metrics.json\` and external evaluation report.

## Intended use

- Research and educational experimentation on leaf-image classification.
- Controlled-dataset baseline development.
- Human-reviewed exploration of candidate crop/disease labels.

## Out-of-scope use

- Autonomous diagnosis or treatment decisions.
- Chemical selection, dosage, or pesticide application instructions.
- Claims of field-level performance based only on PlantVillage.
- Use as a substitute for an agronomist or plant pathologist.

## Training data

The baseline training workflow expects the PlantVillage color export with train, validation, and test directories. The upstream test split must remain held out. The downloader's grouping policy should be reviewed and documented alongside dataset metadata before reporting results. Record the exact dataset inventory fingerprint and source metadata from the generated metrics file.

## Model and preprocessing

- Architecture: ImageNet-pretrained MobileNetV2, frozen convolutional backbone, global average pooling, dropout, dense softmax head.
- Input: RGB image resized to 224 × 224.
- Preprocessing: TensorFlow MobileNetV2 \`preprocess_input\`.
- Training selection: minimum validation loss with early stopping.
- Evaluation: held-out test split, class-wise precision/recall/F1/support, confusion matrix.

## Score interpretation

The returned confidence field is the maximum softmax output. It is **not calibrated** and must not be interpreted as the probability that a disease is present, the severity of disease, or expected treatment success. The configured threshold is a conservative routing heuristic, not a validated clinical or agronomic decision threshold. Calibration and threshold selection require a representative validation dataset and a documented calibration protocol.

## Known limitations and risks

- PlantVillage imagery is controlled and may not represent field lighting, backgrounds, cultivars, growth stages, cameras, or mixed infections.
- Visually similar diseases may be confused.
- Dataset label quality and class imbalance can affect results.
- The model may be uncertain or wrong outside the training distribution.
- A crop-label mismatch is routed to review; absence of a mismatch does not prove the image is correctly identified.
- A high softmax score does not guarantee correctness.
- PlantDoc external evaluation and real wheat-sequence validation are separate pending experiments.
- No disease progression or treatment-effect conclusion is derived from this classifier.

## Human oversight

Low-confidence predictions, crop-label mismatches, model-loading errors, and invalid model outputs do not produce a diagnosis for downstream agents. Even when a label is emitted, it is a research prediction requiring expert review. The workflow separately gates treatment content on reviewed disease-specific evidence.

## Required reporting before release

1. Record dataset version, source, class mapping, split counts and content fingerprint.
2. Report test metrics with per-class support and confusion matrix.
3. Evaluate the frozen model on an external dataset with a reviewed label mapping.
4. Review false positives and false negatives, especially for rare classes.
5. Assess calibration and out-of-distribution behavior before setting a user-facing threshold.
6. Validate with real field images and qualified agricultural experts.
7. Keep model weights, data and generated reports versioned outside source control where appropriate.
