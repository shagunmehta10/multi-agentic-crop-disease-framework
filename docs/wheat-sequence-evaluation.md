# Wheat sequence evaluation manifest

The wheat progression dataset is not committed to this repository. Before evaluation, inspect its original documentation, access conditions, and licence. Build a CSV adapter manifest for observations selected for analysis; do not infer undocumented fields from filenames or assume source records are aligned.

Required columns:

| Column | Meaning |
|---|---|
| sequence_id | Stable identifier shared by observations of the same leaf/plant sequence |
| observation_date | ISO date, YYYY-MM-DD |
| image_path | Image path relative to the manifest file |
| mask_path | Corresponding binary symptom mask path, relative to the manifest |
| alignment_confirmed | Explicit curator confirmation: true or false |

Paths must resolve inside the manifest directory. Images and masks must be readable, have identical dimensions per observation, and masks must contain only pixel values 0 and 255. Observations marked false are excluded. Duplicate dates within a sequence exclude that sequence because chronological pairing would be ambiguous. Adjacent observations with different dimensions are excluded from comparison.

Run from the repository root (Python 3.12 environment with core requirements installed):

```powershell
python scripts/evaluate_wheat_sequences.py --manifest data/wheat/manifest.csv --output reports/wheat_sequence_evaluation.json --markdown-output reports/wheat_sequence_evaluation.md
```

The evaluator sorts observations by date and compares adjacent valid observations within each sequence. It reports counts, per-pair mask-area measurements, days between observations, overall and per-sequence descriptive statistics, excluded rows, and excluded sequences with reasons. The JSON report records the manifest SHA-256, report schema version, Python version, and NumPy version. The CLI also writes a human-readable Markdown report; these reports describe mask measurements, not validated disease outcomes. It does not estimate segmentation quality, validate alignment independently, establish disease severity/progression, or attribute changes to treatment. A successful run on synthetic fixtures or a manifest is not evidence of real-world wheat validation.

Keep raw dataset files and generated reports out of Git unless the dataset licence and repository data policy explicitly permit publication.


## Report interpretation

The overall and per-sequence summaries include mean, median, sample standard deviation, minimum, and maximum for baseline area, follow-up area, absolute percentage-point change, and defined relative change. Empty metric groups are represented with null statistics. Relative change is undefined for zero-baseline pairs and these are counted separately.

These are descriptive summaries of adjacent pairs. Multiple pairs from the same leaf sequence are repeated measurements and must not be treated as independent samples. The current report intentionally does not compute p-values, confidence intervals, treatment effects, or a disease-progression label. For inferential analysis, define the independent experimental unit and statistical model with a domain expert before examining outcomes.
