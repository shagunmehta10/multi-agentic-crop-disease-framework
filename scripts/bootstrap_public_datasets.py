"""Bootstrap approved research data without committing large datasets to Git.

Downloads PlantExpertVQA's 203-card disease knowledge base (CC BY 4.0)
into a separate context-only path, never the evidence corpus. Optionally runs the existing
PlantVillage exporter and copies a bounded, labelled test sample into the
four-agent image dataset folder. PlantExpertVQA images are deliberately not
fed to the PlantVillage classifier because their label space differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

KB_REPO = "rajeshmlresearch/PlantExpertVQA"
KB_REPO_TYPE = "dataset"
KB_TARGET = Path("data/knowledge_base/plantexpertvqa_all_cards.jsonl")
IMAGE_TARGET = Path("data/image_datasets")
PLANTVILLAGE_REPO = "mohanty/PlantVillage"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_knowledge_cards(output: Path) -> dict:
    api = HfApi()
    files = api.list_repo_files(repo_id=KB_REPO, repo_type=KB_REPO_TYPE)
    card_file = next((name for name in files if name == "disease_kb/all_cards.jsonl"), None)
    output.parent.mkdir(parents=True, exist_ok=True)

    if card_file:
        source = Path(hf_hub_download(
            repo_id=KB_REPO, filename=card_file, repo_type=KB_REPO_TYPE
        ))
        shutil.copy2(source, output)
    else:
        card_files = sorted(
            name for name in files
            if name.startswith("disease_kb/") and name.endswith(".json")
        )
        if not card_files:
            raise FileNotFoundError("No disease_kb JSON or all_cards.jsonl found upstream.")
        with output.open("w", encoding="utf-8") as destination:
            for name in card_files:
                source = Path(hf_hub_download(
                    repo_id=KB_REPO, filename=name, repo_type=KB_REPO_TYPE
                ))
                card = json.loads(source.read_text(encoding="utf-8"))
                destination.write(json.dumps(card, ensure_ascii=False) + "\n")

    count = 0
    with output.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Knowledge-card file contains a non-object record.")
                count += 1
    if count == 0:
        raise ValueError("Knowledge-card file is empty.")
    return {
        "dataset": KB_REPO,
        "licence": "CC BY 4.0",
        "file": str(output),
        "cards": count,
        "sha256": sha256(output),
        "authorization": "context_only_no_treatment_authorization",
    }


def download_plantvillage_sample(sample_limit: int) -> dict:
    """Use the repository's audited split exporter, then copy test images only."""
    import subprocess
    import sys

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
        "dataset": PLANTVILLAGE_REPO,
        "licence": "CC BY-SA 3.0; retain attribution and verify current terms",
        "source_split": "official color test split",
        "images_copied": copied,
        "directory": str(IMAGE_TARGET),
        "warning": "The four-agent vision stage still requires the matching trained model artifact and class_names.json.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards-only", action="store_true",
                        help="Download only PlantExpertVQA disease knowledge cards.")
    parser.add_argument("--include-plantvillage-images", action="store_true",
                        help="Also download PlantVillage and copy a bounded test sample.")
    parser.add_argument("--image-limit", type=int, default=24)
    parser.add_argument("--cards-output", type=Path, default=KB_TARGET)
    args = parser.parse_args()
    if args.image_limit < 1 or args.image_limit > 500:
        raise SystemExit("--image-limit must be between 1 and 500")

    results = {"knowledge_base": download_knowledge_cards(args.cards_output)}
    if args.include_plantvillage_images and not args.cards_only:
        results["image_sample"] = download_plantvillage_sample(args.image_limit)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
