"""Download a bounded PlantVillage test sample for the active prediction pipeline."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

IMAGE_TARGET = Path("data/image_datasets")


def download_plantvillage_sample(sample_limit: int) -> dict:
    """Export the audited PlantVillage split and copy test images only."""
    export_dir = Path("data/processed/plantvillage")
    subprocess.run(
        [sys.executable, "scripts/download_plantvillage.py", "--output", str(export_dir)],
        check=True,
    )
    candidates = sorted((export_dir / "test").rglob("*.jpg"))
    if not candidates:
        raise FileNotFoundError("PlantVillage exporter completed without test images.")
    IMAGE_TARGET.mkdir(parents=True, exist_ok=True)
    copied = 0
    for source in candidates[:sample_limit]:
        class_name = source.parent.name
        destination = IMAGE_TARGET / class_name / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1
    return {
        "dataset": "mohanty/PlantVillage",
        "licence": "CC BY-SA 3.0; retain attribution and verify current terms",
        "source_split": "official color test split",
        "images_copied": copied,
        "directory": str(IMAGE_TARGET),
        "warning": "The Vision Agent still requires the matching trained model artifact and class_names.json.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-plantvillage-images", action="store_true",
                        help="Download PlantVillage and copy a bounded test sample.")
    parser.add_argument("--image-limit", type=int, default=24)
    args = parser.parse_args()
    if not args.include_plantvillage_images:
        parser.error("Pass --include-plantvillage-images to download the active prediction dataset.")
    if args.image_limit < 1 or args.image_limit > 500:
        raise SystemExit("--image-limit must be between 1 and 500")
    print(json.dumps({"image_sample": download_plantvillage_sample(args.image_limit)}, indent=2))


if __name__ == "__main__":
    main()
