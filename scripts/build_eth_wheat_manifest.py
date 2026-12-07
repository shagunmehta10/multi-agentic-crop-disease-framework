"""Create a candidate manifest from the ETH wheat raw-image layout."""
from __future__ import annotations

import argparse
from pathlib import Path

from crop_disease.services.eth_wheat_manifest import build_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="ETH dataset raw root containing YYYY/YYYYMMDD/*.JPG")
    parser.add_argument("--aligned-mask-root", type=Path, required=True, help="Directory containing processed aligned symptom masks")
    parser.add_argument("--manifest", type=Path, default=Path("data/wheat/manifest.csv"))
    parser.add_argument("--confirm-aligned-mask-provenance", action="store_true",
                        help="Attest that the selected mask directory contains geometrically aligned masks for these same leaf images.")
    args = parser.parse_args()
    report = build_manifest(args.raw_root, args.aligned_mask_root, args.manifest, args.confirm_aligned_mask_provenance)
    print(f"Matched observations: {report['matched_observations']}")
    print(f"Unique sequences: {report['unique_sequences']}")
    print(f"Sequences with >=2 observations: {report['sequences_with_at_least_two_observations']}")
    print(f"Excluded images: {report['excluded_images']}")
    print(f"Candidate manifest: {report['candidate_manifest']}")
    print(f"Inventory report: {Path(report['candidate_manifest']).with_suffix('.inventory.json')}")


if __name__ == "__main__":
    main()
