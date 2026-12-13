"""Provision the same versioned PlantVillage smoke-test sample used by the API."""
from __future__ import annotations

import argparse
import json

from crop_disease.agents.vision import _download_model_artifacts, _load_class_names, _model_paths
from crop_disease.services.image_dataset_bootstrap import (
    DEFAULT_SAMPLE_LIMIT,
    bootstrap_plantvillage_test_sample,
)

IMAGE_TARGET = "data/image_datasets"


def download_plantvillage_sample(sample_limit: int) -> dict:
    """Use the model's exact class list and the API's single approved source."""
    if not 1 <= sample_limit <= 100:
        raise ValueError("image limit must be between 1 and 100")
    _download_model_artifacts()
    _, class_path = _model_paths()
    if not class_path.is_file():
        raise FileNotFoundError(
            "Model class_names.json is unavailable. Configure the matching model artifacts first."
        )
    class_names = _load_class_names(class_path)
    return bootstrap_plantvillage_test_sample(
        IMAGE_TARGET, class_names, limit=sample_limit
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-plantvillage-images", action="store_true",
                        help="Download the approved held-out PlantVillage smoke-test sample.")
    parser.add_argument("--image-limit", type=int, default=DEFAULT_SAMPLE_LIMIT)
    args = parser.parse_args()
    if not args.include_plantvillage_images:
        parser.error("Pass --include-plantvillage-images to provision the active prediction dataset.")
    result = download_plantvillage_sample(args.image_limit)
    print(json.dumps({"image_sample": result}, indent=2))


if __name__ == "__main__":
    main()
