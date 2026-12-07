"""Run the ETH wheat real-data integrity audit and write JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crop_disease.services.eth_wheat_audit import audit_eth_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/eth_wheat_integrity_audit.json"))
    parser.add_argument("--sample-limit", type=int, default=12)
    args = parser.parse_args()
    if args.sample_limit < 0:
        parser.error("--sample-limit must be non-negative")
    report = audit_eth_manifest(args.manifest, args.sample_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Input rows: {report['metadata']['input_rows']}")
    print(f"Valid image/mask pairs: {report['metadata']['valid_image_mask_pairs']}")
    print(f"Excluded rows: {report['metadata']['excluded_rows']}")
    print(f"Sequences with >=2 observations: {report['metadata']['sequences_with_two_or_more_observations']}")
    print(f"Audit report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
