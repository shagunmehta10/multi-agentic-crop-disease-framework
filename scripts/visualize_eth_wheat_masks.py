"""Generate a visual gallery for ETH wheat image/mask pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crop_disease.services.eth_wheat_visualization import build_visual_inspection_gallery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eth_wheat_visual_inspection"))
    parser.add_argument("--max-pairs", type=int, default=24)
    args = parser.parse_args()
    if args.max_pairs < 1:
        parser.error("--max-pairs must be at least 1")
    report = build_visual_inspection_gallery(args.manifest, args.output_dir, args.max_pairs)
    print(f"Valid pairs: {report['metadata']['valid_pairs']}")
    print(f"Rendered pairs: {report['metadata']['rendered_pairs']}")
    print(f"Excluded rows: {report['metadata']['excluded_rows']}")
    print(f"Gallery: {args.output_dir.resolve()}")
    print(f"Index: {(args.output_dir / 'visual_inspection_index.json').resolve()}")


if __name__ == "__main__":
    main()
