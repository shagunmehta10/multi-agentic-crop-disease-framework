"""Run reproducible metadata validation and paired-mask wheat evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crop_disease.services.wheat_evaluation import evaluate_wheat_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV manifest using docs/wheat-sequence-evaluation.md.")
    parser.add_argument("--output", type=Path, default=Path("reports/wheat_sequence_evaluation.json"))
    args = parser.parse_args()
    report = evaluate_wheat_manifest(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Input observations: {report['metadata']['input_rows']}")
    print(f"Valid observations: {report['metadata']['valid_observations']}")
    print(f"Paired comparisons: {report['metadata']['paired_comparisons']}")
    print(f"Excluded rows: {report['metadata']['excluded_rows']}")
    print(f"Excluded sequences: {report['metadata']['excluded_sequences']}")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
