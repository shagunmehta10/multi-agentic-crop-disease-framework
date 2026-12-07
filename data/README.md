# Dataset storage

Raw and exported dataset files belong under this directory but are excluded from Git.

## PlantVillage

Run from the repository root after installing `requirements-ml.txt`:

```powershell
python scripts/download_plantvillage.py
```

The script downloads the `color` configuration from `mohanty/PlantVillage`, then exports images into:

- `data/processed/plantvillage/train/<class>/`
- `data/processed/plantvillage/validation/<class>/`
- `data/processed/plantvillage/test/<class>/`

Validation is split by `leaf_id` from the supplied training split so images of the same physical leaf do not leak across train and validation. The original test split is retained. The source dataset is approximately 2.2 GB; allow additional disk space for extracted JPEG copies.

Dataset card: https://huggingface.co/datasets/mohanty/PlantVillage

The Hugging Face dataset card identifies the licence as CC BY-SA 3.0. Preserve attribution and check the current terms before redistributing data or derived assets. Do not commit downloaded images to this repository.


## Wheat progression experiment

The repository does not commit the ETH Zurich wheat sequence dataset. Obtain it from the original project/DOI and follow its access and licence terms. The experimental endpoint `POST /monitor/compare-aligned-masks` requires four paired inputs: baseline leaf image, follow-up leaf image, and a binary symptom mask for each image. Images and masks must have identical dimensions and be geometrically aligned; both observations must belong to the same leaf sequence. The endpoint measures mask foreground area only. It does not create segmentation masks or validate disease progression. See the endpoint documentation in the API.
