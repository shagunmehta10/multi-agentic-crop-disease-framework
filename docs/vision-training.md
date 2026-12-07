# Vision model: training and evaluation

## Baseline

The first vision baseline uses ImageNet-pretrained MobileNetV2 with a frozen convolutional base and a newly trained classification head. Input size is 224 x 224 RGB. Training defaults to five epochs and batch size 16 to keep the first experiment manageable on CPU.

## Setup

Install the core requirements first, then install the optional ML stack:

```powershell
pip install -r requirements-ml.txt
```

Download and prepare PlantVillage:

```powershell
python scripts/download_plantvillage.py
```

Train:

```powershell
python scripts/train_vision.py --epochs 5 --batch-size 16
```

Outputs are written to `models/`:

- `plant_disease_mobilenetv2.keras`
- `class_names.json`
- `evaluation_metrics.json`

Set `CROP_DISEASE_MODEL_PATH` and optionally `CROP_DISEASE_CLASS_NAMES_PATH` to load a model from another location.

## Evaluation caveats

PlantVillage test performance is an in-dataset benchmark, not proof of real-field accuracy. Leaves are photographed in relatively controlled conditions. A separate evaluation on PlantDoc or other field images is required before claiming field robustness. The model only predicts its known PlantVillage classes; it must not be used to infer severity or prescribe pesticide dosage.
