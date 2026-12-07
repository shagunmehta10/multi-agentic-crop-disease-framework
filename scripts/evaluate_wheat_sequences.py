"""Run reproducible metadata validation and paired-mask wheat evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crop_disease.services.wheat_evaluation import evaluate_wheat_manifest




def _fmt(stats: dict) -> str:
    if stats["count"] == 0:
        return "n=0; no values"
    return (
        f"n={stats['count']}, mean={stats['mean']}, median={stats['median']}, "
        f"SD={stats['sample_std_dev']}, range=[{stats['min']}, {stats['max']}]"
    )


def render_markdown_report(report: dict) -> str:
    metadata = report["metadata"]
    reproducibility = report["reproducibility"]
    summary = report["summary"]
    lines = [
        "# Wheat sequence mask-area evaluation", "",
        f"- Status: {report['status']}",
        f"- Manifest: {report['manifest']}",
        f"- Manifest SHA-256: {reproducibility['manifest_sha256']}",
        f"- Report schema: {reproducibility['report_schema_version']}",
        f"- Python: {reproducibility['python_version']}; NumPy: {reproducibility['numpy_version']}",
        "", "## Dataset accounting", "",
        "| Measure | Count |", "|---|---:|",
        f"| Input rows | {metadata['input_rows']} |",
        f"| Valid observations | {metadata['valid_observations']} |",
        f"| Excluded rows | {metadata['excluded_rows']} |",
        f"| Sequences with valid observations | {metadata['sequences_with_valid_observations']} |",
        f"| Excluded sequences | {metadata['excluded_sequences']} |",
        f"| Adjacent paired comparisons | {metadata['paired_comparisons']} |",
        "", "## Overall descriptive measurements", "",
        "| Metric | Descriptive statistics |", "|---|---|",
        f"| Change (percentage points) | {_fmt(summary['all_pairs']['change_percentage_points'])} |",
        f"| Baseline mask area (%) | {_fmt(summary['all_pairs']['baseline_mask_area_percent'])} |",
        f"| Follow-up mask area (%) | {_fmt(summary['all_pairs']['follow_up_mask_area_percent'])} |",
        f"| Relative change (%) | {_fmt(summary['all_pairs']['relative_change_percent'])} |",
        "", "## Per-sequence results", "",
        "| Sequence | Pairs | Mean change (pp) | Median change (pp) | Range (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summary["per_sequence"]:
        stats = item["change_percentage_points"]
        if stats["count"]:
            range_text = f"{stats['min']} to {stats['max']}"
            mean, median = str(stats["mean"]), str(stats["median"])
        else:
            range_text, mean, median = "n/a", "n/a", "n/a"
        sequence = item["sequence_id"].replace("|", "\\\\|")
        lines.append(f"| {sequence} | {item['paired_comparisons']} | {mean} | {median} | {range_text} |")
    lines.extend(["", "## Exclusions", ""])
    if report["excluded_rows"]:
        lines.extend(["### Excluded manifest rows", "", "| Row | Reason |", "|---:|---|"])
        for item in report["excluded_rows"]:
            reason = item["reason"].replace("|", "\\\\|")
            lines.append(f"| {item['row']} | {reason} |")
        lines.append("")
    else:
        lines.extend(["No manifest rows were excluded.", ""])
    if report["excluded_sequences"]:
        lines.extend(["### Excluded sequences or pairs", "", "| Sequence | Reason |", "|---|---|"])
        for item in report["excluded_sequences"]:
            sequence = item["sequence_id"].replace("|", "\\\\|")
            lines.append(f"| {sequence} | {item['reason']} |")
        lines.append("")
    else:
        lines.extend(["No sequences or adjacent pairs were excluded at sequence level.", ""])
    lines.extend(["## Interpretation limitations", ""])
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    lines.extend([
        "", "## Reproducibility note", "",
        "The manifest SHA-256 identifies the exact CSV used. Preserve source dataset version, licence, file inventory, preprocessing provenance, and manual visual-review records separately. Descriptive pair-level statistics are not inferential tests; repeated pairs from one sequence are not independent samples.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV manifest using docs/wheat-sequence-evaluation.md.")
    parser.add_argument("--output", type=Path, default=Path("reports/wheat_sequence_evaluation.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("reports/wheat_sequence_evaluation.md"))
    args = parser.parse_args()
    report = evaluate_wheat_manifest(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Input observations: {report['metadata']['input_rows']}")
    print(f"Valid observations: {report['metadata']['valid_observations']}")
    print(f"Paired comparisons: {report['metadata']['paired_comparisons']}")
    print(f"Excluded rows: {report['metadata']['excluded_rows']}")
    print(f"Excluded sequences: {report['metadata']['excluded_sequences']}")
    print(f"JSON report: {args.output.resolve()}")
    print(f"Markdown report: {args.markdown_output.resolve()}")


if __name__ == "__main__":
    main()
