# ETH Zurich wheat time-series dataset integration

## Source and scientific scope

Use the ETH Zurich dataset *High-Resolution Leaf Image Sequences with Geometric Alignment for Dynamic Trait Extraction* (Anderegg, 2025 dataset record; associated 2026 Scientific Data paper). Dataset DOI: https://doi.org/10.3929/ethz-b-000739194. The repository record identifies it as open access under CC BY 4.0. Cite both the dataset record and the associated paper when publishing results.

The associated paper describes 12,520 RGB images across 1,032 wheat leaf time series, with processed aligned leaf images, symptom segmentation masks, transformation information, and metadata. The upstream processing toolkit is https://github.com/and-jonas/sympathique-wheat.

## Acquisition and provenance

Download the dataset from the ETH Zurich research collection using its official access/download flow. Read the supplied dataset README and retain its version, file inventory, attribution, and licence with the local research records. Do not put the full dataset or access credentials in this repository.

The paper describes raw observations under date-event folders in the form `raw/YYYY/YYYYMMDD/`. The upstream SYMPATHIQUE-Wheat `DatasetTools.utils.get_series` groups a leaf sequence using underscore-separated filename tokens 3 and 4 (zero-based indexes 2 and 3). This project uses that documented rule as a candidate sequence key; cross-check it against the supplied metadata before interpreting results.

## Build a candidate manifest

First inspect the downloaded dataset and identify the directory that contains the processed, geometrically aligned symptom masks. Do not point this argument at raw masks, predicted unaligned masks, or arbitrary segmentation outputs.

From the project root:

```powershell
python scripts/build_eth_wheat_manifest.py --raw-root "D:\datasets\eth-wheat\raw" --aligned-mask-root "D:\datasets\eth-wheat\processed\aligned-masks" --manifest data/wheat/manifest.csv
```

The manifest must be stored inside the common dataset root so all image and mask paths remain relative to that root. This is required by the evaluator, which rejects paths escaping the manifest directory. The command matches masks to images only by exact filename stem, rejects missing or ambiguous matches, derives dates from the documented YYYY/YYYYMMDD directory structure, and writes an inventory JSON beside the manifest. The directory names above are examples; replace them with the actual directories in the downloaded release.

The generated manifest defaults `alignment_confirmed=false`. After verifying the aligned-mask directory against the dataset README, upstream processing outputs, and transformation provenance, rerun with `--confirm-aligned-mask-provenance`. This is an explicit operator attestation, not an automated alignment-quality test.

Then run:

```powershell
python scripts/evaluate_wheat_sequences.py --manifest data/wheat/manifest.csv --output reports/wheat_sequence_evaluation.json
```

## Important interpretation boundaries

- Sequence grouping by filename is a documented upstream convention, but must be reconciled with the dataset metadata.
- Exact filename matching does not prove that a mask belongs to the same processing version or is a symptom mask rather than another mask type.
- Confirm that mask values and classes match the binary symptom-mask assumptions in this project's evaluator before use. The upstream toolkit may store categorical/multi-class masks; do not convert them to foreground/background without defining and documenting the symptom classes being counted.
- Registration provenance and transformation quality should be audited before treating masks as aligned.
- This workflow reports pixel-mask area measurements. It does not validate a disease-severity scale, prove biological progression, or estimate treatment efficacy.
- The first real-data run must report actual included/excluded counts and a manually reviewed sample. Until then, real wheat validation remains pending.
