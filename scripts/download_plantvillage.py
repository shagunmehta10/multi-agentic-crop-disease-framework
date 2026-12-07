"""Download and export the color PlantVillage images from Hugging Face.

The upstream train/test split files are preserved. Validation is carved out of
the upstream training split by leaf ID to reduce near-duplicate leakage.
Raw and processed images stay under data/ and are never committed to Git.
"""
from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm.auto import tqdm

REPO_ID = "mohanty/PlantVillage"
OUTPUT_DIR = Path("data/processed/plantvillage")
CACHE_DIR = Path("data/raw/plantvillage")
SEED = 42


def leaf_id_for(class_name: str, file_name: str, leaf_map: dict) -> str:
    image_identifier = file_name.replace("_final_masked", "")
    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]
    image_identifier = image_identifier.split("copy")[0]
    for suffix in (".jpg", ".JPG", ".png", ".PNG"):
        image_identifier = image_identifier.replace(suffix, "")
    image_identifier = image_identifier.strip()
    lookup_key = image_identifier.lower().strip()
    suggestions = leaf_map.get(lookup_key)
    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0]
        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion
    return f"fallback_{image_identifier}"


def read_paths(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_image_path(root: Path, relative_path: str) -> Path:
    posix_path = PurePosixPath(relative_path)
    if posix_path.is_absolute() or ".." in posix_path.parts:
        raise ValueError(f"Unsafe image path in split file: {relative_path}")
    path = root.joinpath(*posix_path.parts)
    if not path.is_file():
        raise FileNotFoundError(f"Image listed in split file was not found: {path}")
    return path


def export_split(paths: list[str], split_name: str, image_root: Path,
                 output_dir: Path, class_names: set[str]) -> int:
    count = 0
    for index, relative_path in enumerate(tqdm(paths, desc=f"Exporting {split_name}")):
        parts = PurePosixPath(relative_path).parts
        if len(parts) < 4 or parts[0] != "raw" or parts[1] != "color":
            raise ValueError(f"Unexpected PlantVillage image path: {relative_path}")
        class_name = parts[2]
        source = safe_image_path(image_root, relative_path)
        destination = output_dir / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            image.convert("RGB").save(destination / f"{split_name}_{index:06d}.jpg", quality=92)
        class_names.add(class_name)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if not 0.05 <= args.validation_fraction <= 0.25:
        raise SystemExit("--validation-fraction must be between 0.05 and 0.25")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading PlantVillage archive and official split metadata...")
    archive = Path(hf_hub_download(REPO_ID, "data.zip", repo_type="dataset",
                                   local_dir=CACHE_DIR))
    train_file = Path(hf_hub_download(REPO_ID, "splits/color_train.txt",
                                      repo_type="dataset", local_dir=CACHE_DIR))
    test_file = Path(hf_hub_download(REPO_ID, "splits/color_test.txt",
                                     repo_type="dataset", local_dir=CACHE_DIR))
    leaf_map_file = Path(hf_hub_download(REPO_ID, "leaf_grouping/leaf-map.json",
                                         repo_type="dataset", local_dir=CACHE_DIR))

    extract_dir = CACHE_DIR / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".plantvillage_extracted"
    if not marker.exists():
        print("Extracting image archive (this may take a while)...")
        with zipfile.ZipFile(archive) as zf:
            root = extract_dir.resolve()
            for member in zf.infolist():
                target = (extract_dir / member.filename).resolve()
                if target != root and root not in target.parents:
                    raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
            zf.extractall(extract_dir)
        marker.write_text("ok", encoding="utf-8")

    image_root = extract_dir
    if not (image_root / "raw" / "color").is_dir():
        candidates = [p for p in extract_dir.iterdir()
                      if p.is_dir() and (p / "raw" / "color").is_dir()]
        if len(candidates) != 1:
            raise FileNotFoundError("Could not locate raw/color inside the extracted archive.")
        image_root = candidates[0]

    train_paths = read_paths(train_file)
    test_paths = read_paths(test_file)
    leaf_map = json.loads(leaf_map_file.read_text(encoding="utf-8"))

    # Keep the upstream test split untouched; carve validation from train by leaf ID.
    groups: dict[str, list[str]] = {}
    for relative_path in train_paths:
        parts = PurePosixPath(relative_path).parts
        if len(parts) < 4:
            raise ValueError(f"Unexpected path in train split: {relative_path}")
        leaf_id = leaf_id_for(parts[2], parts[3], leaf_map)
        groups.setdefault(leaf_id, []).append(relative_path)

    leaf_ids = list(groups)
    random.Random(SEED).shuffle(leaf_ids)
    validation_leaf_count = max(1, round(len(leaf_ids) * args.validation_fraction))
    validation_leaf_ids = set(leaf_ids[:validation_leaf_count])
    validation_paths = [p for leaf_id in validation_leaf_ids for p in groups[leaf_id]]
    train_paths_final = [p for leaf_id in leaf_ids[validation_leaf_count:] for p in groups[leaf_id]]

    args.output.mkdir(parents=True, exist_ok=True)
    class_names: set[str] = set()
    train_count = export_split(train_paths_final, "train", image_root, args.output, class_names)
    validation_count = export_split(validation_paths, "validation", image_root, args.output, class_names)
    test_count = export_split(test_paths, "test", image_root, args.output, class_names)

    metadata = {
        "dataset": REPO_ID,
        "configuration": "color",
        "license": "CC BY-SA 3.0 (verify current dataset terms before redistribution)",
        "seed": SEED,
        "split_method": "upstream leaf-grouped test retained; validation grouped by leaf_id from upstream train",
        "counts": {"train": train_count, "validation": validation_count, "test": test_count},
        "num_classes": len(class_names),
        "class_names": sorted(class_names),
    }
    (args.output / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata["counts"], indent=2))
    print(f"Classes: {len(class_names)}")
    print(f"Export complete: {args.output.resolve()}")


if __name__ == "__main__":
    main()
