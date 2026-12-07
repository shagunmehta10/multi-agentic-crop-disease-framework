# Reproducible MobileNetV2 training

## Baseline

The vision baseline uses ImageNet-pretrained MobileNetV2 with a frozen convolutional base and a newly trained classification head. Input size is 224 × 224 RGB. The default run is 10 epochs with batch size 32; begin with a short smoke run on CPU.

## Environment (Windows PowerShell, Python 3.12)

Activate the existing environment and install the optional ML dependencies:

\`\`\`powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-ml.txt
\`\`\`

If creating the environment for the first time:

\`\`\`powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pip install -r requirements-ml.txt
\`\`\`

## Prepare PlantVillage

\`\`\`powershell
python scripts/download_plantvillage.py
\`\`\`

The downloader preserves the upstream test split and carves validation from the upstream training split using leaf grouping. The exported layout must contain \`train\`, \`validation\`, and \`test\` folders with identical class-directory names and at least one supported image per class in each split.

## Train

First run a short smoke test:

\`\`\`powershell
python scripts/train_vision.py --data ".\data\processed\plantvillage" --epochs 2 --batch-size 16 --seed 42
\`\`\`

Then run the longer baseline after confirming the environment:

\`\`\`powershell
python scripts/train_vision.py --data ".\data\processed\plantvillage" --epochs 10 --batch-size 32 --seed 42 --learning-rate 0.001 --patience 3
\`\`\`

Optional arguments: \`--data\`, \`--output\`, \`--epochs\`, \`--batch-size\`, \`--seed\`, \`--learning-rate\`, and \`--patience\`.

## Generated artifacts

By default, outputs are written under \`models/\`:

- \`plant_disease_mobilenetv2.keras\`: best validation-loss checkpoint.
- \`class_names.json\`: exact ordered output class names for inference.
- \`training_history.csv\`: per-epoch training and validation loss/accuracy.
- \`training_curves.png\`: training and validation loss/accuracy plots.
- \`evaluation_metrics.json\`: test loss/accuracy, per-class precision/recall/F1/support, confusion matrix, class order, split counts, dataset fingerprint, dataset metadata checksum, environment versions, training parameters, and artifact checksums.

The dataset fingerprint hashes every supported image's content as well as its relative path and size. This requires reading all image bytes before training. It is a byte-integrity fingerprint, not proof of dataset authenticity.

## Evaluation caveats

The test folder is evaluated after model selection using validation loss. Do not use test metrics to tune hyperparameters. PlantVillage contains controlled images and its test score does not establish field performance. Run the separate PlantDoc evaluation with an explicitly reviewed class mapping after training.

The script sets Python, NumPy, and TensorFlow seeds and requests deterministic TensorFlow operations where supported. Bitwise-identical training is not guaranteed across hardware, drivers, TensorFlow builds, or operations without deterministic kernels. CI tests only the dependency-light dataset validation and hashing helpers; CI does not download PlantVillage, train a model, or claim accuracy.

## Troubleshooting

- TensorFlow import errors: use Python 3.12 and install \`requirements-ml.txt\` in the active environment.
- Missing split or class folders: rerun the downloader and inspect \`data/processed/plantvillage/dataset_metadata.json\`.
- Metadata class names or counts disagree with directories: do not silently edit class order; rebuild the dataset export or reconcile its metadata.
- Out-of-memory errors: lower \`--batch-size\` to 8 or 16.

Set \`CROP_DISEASE_MODEL_PATH\` and optionally \`CROP_DISEASE_CLASS_NAMES_PATH\` to load a model from another location. Do not commit raw datasets, model weights, or generated evaluation artifacts.


## Experiment tracking

Every training run writes a unique JSON manifest under `models/experiments/`. The manifest includes a UUID run ID, UTC creation time, optional source revision (`GITHUB_SHA` or `GIT_COMMIT`), dataset inventory fingerprint, metadata checksum, class order, training parameters, runtime versions, and SHA-256 checksums/sizes for the model, class list, history, plot and metrics report. The evaluation JSON links to the manifest by run ID. Preserve the complete `models/` output directory when archiving an experiment. A manifest proves recorded file identity, not dataset authenticity or scientific validity.


## Lightweight ONNX inference export

TensorFlow/Keras remains the training and local-development format. For a small hosted API instance, export the trained model to ONNX so production inference can use ONNX Runtime without installing the full TensorFlow runtime. Install the export tools locally with `pip install tf2onnx onnxruntime`, then run:

```powershell
python scripts/export_onnx.py --model .\models\plant_disease_mobilenetv2.keras --classes .\models\class_names.json --output .\models\plant_disease_mobilenetv2.onnx
```

The exporter validates output dimensions and compares ONNX Runtime output with Keras output on a deterministic input. The maximum absolute difference is recorded in `models/onnx_export_metadata.json`. Upload the ONNX model and class-name file to the configured hosted artifact location. The API prefers ONNX when `CROP_DISEASE_ONNX_MODEL_PATH` exists; otherwise it retains the TensorFlow/Keras local inference path. Both paths use 224 × 224 RGB input and MobileNetV2 preprocessing to [-1, 1].
