"""Download and export PlantVillage with leaf-group-safe train/validation splits.

Raw and processed images stay under data/ and are never committed to Git.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from PIL import Image
from tqdm.auto import tqdm

REPO_ID = "mohanty/PlantVillage"
OUTPUT_DIR = Path("data/processed/plantvillage")
SEED = 42


def class_name_for(dataset, value) -> str:
    feature = dataset.features["label"]
    if isinstance(value, int):
        return feature.int2str(value)
    return str(value)


def export_split(dataset, split_name: str, output_dir: Path, class_names: set[str]) -> int:
    count = 0
    for index, row in enumerate(tqdm(dataset, desc=f"Exporting {split_name}")):
        class_name = class_name_for(dataset, row["label"])
        class_names.add(class_name)
        image = row["image"]
        if image is None:
            continue
        destination = output_dir / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(destination / f"{split_name}_{index:06d}.jpg", quality=92)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if not 0.05 <= args.validation_fraction <= 0.25:
        raise SystemExit("--validation-fraction must be between 0.05 and 0.25")

    print("Loading PlantVillage color configuration from Hugging Face...")
    dataset = load_dataset(REPO_ID, "default", trust_remote_code=True)
    train_data = dataset["train"]
    test_data = dataset["test"]

    # Split by physical leaf ID, not individual image, to avoid near-duplicate leakage.
    leaf_ids = sorted(set(train_data["leaf_id"]))
    random.Random(SEED).shuffle(leaf_ids)
    validation_count = max(1, round(len(leaf_ids) * args.validation_fraction))
    validation_ids = set(leaf_ids[:validation_count])
    train_ids = set(leaf_ids[validation_count:])
    train_subset = train_data.filter(lambda row: row["leaf_id"] in train_ids)
    validation_subset = train_data.filter(lambda row: row["leaf_id"] in validation_ids)

    args.output.mkdir(parents=True, exist_ok=True)
    class_names: set[str] = set()
    train_count = export_split(train_subset, "train", args.output, class_names)
    validation_count_images = export_split(validation_subset, "validation", args.output, class_names)
    test_count = export_split(test_data, "test", args.output, class_names)

    metadata = {
        "dataset": REPO_ID,
        "configuration": "color",
        "license": "CC BY-SA 3.0 (verify current dataset terms before redistribution)",
        "seed": SEED,
        "split_method": "leaf_id grouped; original test split retained",
        "counts": {"train": train_count, "validation": validation_count_images, "test": test_count},
        "num_classes": len(class_names),
        "class_names": sorted(class_names),
    }
    (args.output / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata["counts"], indent=2))
    print(f"Export complete: {args.output.resolve()}")


if __name__ == "__main__":
    main()
