# ETH Zurich wheat time-series dataset integration

> **Archived research note — not part of the active AgroMind prediction workflow.** ETH wheat sequences are not registered, downloaded, or used by the production Vision, Reasoning, or Treatment agents. The current active prediction dataset is PlantVillage only. Keep this document only as historical research material; do not provision this dataset for the live service.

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
python scripts/build_eth_wheat_manifest.py --raw-root "D:\datasets\eth-wheat\raw" --aligned-mask-root "D:\datasets\eth-wheat\processed\aligned-masks" --manifest "D:\datasets\eth-wheat\manifest.csv"
```

The manifest must be stored inside the common dataset root so all image and mask paths remain relative to that root. This is required by the evaluator, which rejects paths escaping the manifest directory. The command matches masks to images only by exact filename stem, rejects missing or ambiguous matches, derives dates from the documented YYYY/YYYYMMDD directory structure, and writes an inventory JSON beside the manifest. The directory names above are examples; replace them with the actual directories in the downloaded release.

The generated manifest defaults `alignment_confirmed=false`. After verifying the aligned-mask directory against the dataset README, upstream processing outputs, and transformation provenance, rerun with `--confirm-aligned-mask-provenance`. This is an explicit operator attestation, not an automated alignment-quality test.

The builder declares `mask_encoding=eth_sympathique_6class_scaled_0_255`. Upstream `Processors/MaskAligner.py` combines symptom segmentation classes with detection-point classes, then scales integer class values by `255/6`. In the evaluator, values within 3 grayscale values of the expected seven class levels (0-6) are mapped to the nearest class; classes 1-4 are counted as segmentation foreground, while classes 5-6 (rust pustule/pycnidia point detections in the upstream code) are excluded from area. This decoding convention must be visually checked against representative masks and the upstream model class mapping before interpreting measurements. Interpolated pixels are assigned to the nearest class level.

## Generate visual inspection evidence

Before interpreting mask measurements, generate a deterministic contact-sheet gallery for a bounded sample of the manifest. Each PNG contains the original leaf image, a six-class color map, and a blended overlay. The JSON index records source paths, sequence/date, dimensions, and the curator-supplied alignment flag.

```powershell
python scripts/visualize_eth_wheat_masks.py --manifest "D:\datasets\eth-wheat\manifest.csv" --output-dir reports/eth_wheat_visual_inspection --max-pairs 24
```

Open the PNG files and manually check that the mask follows the correct leaf and symptom regions. The class colors are arbitrary identifiers, not biological labels. Compare the rendered class IDs against the upstream class definitions and retain reviewer notes separately. A gallery generated successfully is not evidence that registration is correct.

## Run paired measurements

Only after reviewing the audit, confirming the source mask semantics, and verifying alignment provenance, run:

```powershell
python scripts/evaluate_wheat_sequences.py --manifest "D:\datasets\eth-wheat\manifest.csv" --output reports/wheat_sequence_evaluation.json
```

## Important interpretation boundaries

- Sequence grouping by filename is a documented upstream convention, but must be reconciled with the dataset metadata.
- Exact filename matching does not prove that a mask belongs to the same processing version or is a symptom mask rather than another mask type.
- The ETH evaluator explicitly decodes the upstream six-class intensity representation. This is a project-defined grouping of classes 1-4 as segmentation foreground; it is not a validated severity score. Review class mapping and sample masks before use.
- Registration provenance and transformation quality should be audited before treating masks as aligned.
- This workflow reports pixel-mask area measurements. It does not validate a disease-severity scale, prove biological progression, or estimate treatment efficacy.
- The first real-data run must report actual included/excluded counts and a manually reviewed sample. Until then, real wheat validation remains pending.


## Create a dataset provenance and checksum inventory

After building the candidate manifest and before running the paired evaluator, create a SHA-256 inventory of the manifest and every unique image/mask file it references:

```powershell
python scripts/eth_wheat_provenance.py create --manifest "D:\datasets\eth-wheat\manifest.csv" --output "reports/eth_wheat_provenance.json" --dataset-version "REPLACE_WITH_RELEASE_VERSION"
```

The inventory records each relative file path, byte size, SHA-256 digest, manifest digest, dataset metadata declarations, and invalid references. Files are hashed in chunks; source files are not modified. The inventory stores the dataset root so it can be saved under `reports/` and still verify the original manifest-relative files.

Recheck the inventory later, for example after copying the dataset to a different drive only if you deliberately regenerate the inventory for that location:

```powershell
python scripts/eth_wheat_provenance.py verify --inventory "reports/eth_wheat_provenance.json"
```

A successful verification means the referenced files match the hashes recorded in that inventory. It does not prove that the inventory itself is authentic, that the dataset came from ETH Zurich, or that the image/mask pairing and biological labels are scientifically correct. The dataset version and licence are operator-supplied declarations and must be checked against the official release metadata. The default licence string is a reminder to verify the downloaded release, not legal confirmation.

Keep the inventory private if its absolute dataset root reveals personal or institution-specific paths. Before sharing, review the JSON and consider generating a redacted copy that preserves relative paths and checksums without exposing local machine paths. Do not modify the original verification inventory after it is generated.
