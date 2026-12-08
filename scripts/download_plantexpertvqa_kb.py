"""Download only PlantExpertVQA structured disease knowledge cards."""
from __future__ import annotations
import argparse, hashlib, json, urllib.request
from pathlib import Path
SOURCE_URL = "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA/resolve/main/disease_kb/all_cards.jsonl"
DEFAULT_OUTPUT = Path("data/knowledge_base/plantexpertvqa_all_cards.jsonl")
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expected-cards", type=int, default=203)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force: parser.error(f"{args.output} exists; use --force to replace it.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "AgroMultiAgent-research-prototype/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response: payload = response.read()
    text = payload.decode("utf-8")
    cards = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not cards or not all(isinstance(card, dict) for card in cards): raise ValueError("Downloaded file is not JSONL objects.")
    if args.expected_cards and len(cards) != args.expected_cards: raise ValueError(f"Expected {args.expected_cards} cards, received {len(cards)}.")
    args.output.write_bytes(payload)
    manifest = {"dataset":"PlantExpertVQA","source_url":SOURCE_URL,"source_file":"disease_kb/all_cards.jsonl","cards_downloaded":len(cards),"sha256":hashlib.sha256(payload).hexdigest(),"licence":"CC BY 4.0 per dataset card; check constituent source terms","downloaded_file":str(args.output),"images_downloaded":False,"qa_splits_downloaded":False,"treatment_authorization":False}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0
if __name__ == "__main__": raise SystemExit(main())
