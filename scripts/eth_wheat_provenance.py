"""Create or verify a SHA-256 inventory for an ETH wheat manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crop_disease.services.eth_wheat_provenance import (
    create_provenance_inventory,
    verify_provenance_inventory,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="Hash manifest-referenced image and mask files")
    create.add_argument("--manifest", type=Path, required=True)
    create.add_argument("--output", type=Path, default=Path("reports/eth_wheat_provenance.json"))
    create.add_argument("--dataset-name", default="ETH wheat leaf image sequences")
    create.add_argument("--dataset-version")
    create.add_argument("--source-doi", default="10.3929/ethz-b-000739194")
    create.add_argument("--licence", default="CC BY 4.0 (verify against the downloaded release)")

    verify = commands.add_parser("verify", help="Recheck hashes from an existing inventory")
    verify.add_argument("--inventory", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "create":
        report = create_provenance_inventory(
            args.manifest,
            args.output,
            dataset_name=args.dataset_name,
            dataset_version=args.dataset_version,
            source_doi=args.source_doi,
            licence=args.licence,
        )
        print(f"Unique files hashed: {report['accounting']['unique_files_hashed']}")
        print(f"Invalid references: {report['accounting']['invalid_file_references']}")
        print(f"Inventory: {args.output.resolve()}")
    else:
        report = verify_provenance_inventory(args.inventory)
        print(f"Status: {report['status']}")
        print(f"Files verified: {report['files_valid']}/{report['files_checked']}")
        print(f"Manifest valid: {report['manifest_valid']}")
        if report["status"] != "verified":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
