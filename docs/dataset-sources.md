# Dataset sources and acceptance register

The live machine-readable register is [registry.json](../data/datasets/registry.json). It records intended use separately from actual readiness. A listed source is not automatically downloaded, verified or approved for model training.

## Core sources

| Source | Role | Coverage / limitation | Status |
|---|---|---|---|
| PlantVillage | Existing image benchmark and model baseline | 14 crop species, 38 classes; controlled backgrounds | Previously used |
| PlantDoc | External image validation | Multi-crop, natural-background images; taxonomy mapping required | Download and mapping pending |
| ETH Zurich wheat sequences | Disease progression and monitoring research | Wheat only; sequence and metadata inspection required | Download and audit pending |
| Zenodo soil-weather-disease candidate | Structured disease + soil + weather analysis | Catalogue reports 250,000 records; underlying data not verified | Candidate only |

## Government and institutional sources

- [India Open Government Data](https://data.gov.in/) — choose individual crop, pest/disease or agricultural datasets after checking metadata and update dates.
- [ICAR](https://icar.gov.in/) — use relevant research and extension guidance as evidence sources; verify publication-level reuse terms.
- [Soil Health Card](https://soilhealth.dac.gov.in/) — potential soil context; access and reuse permission must be confirmed.
- [India Meteorological Department](https://mausam.imd.gov.in/) — select official observation products and check location/time resolution and reuse terms.

These are portals or knowledge publishers, not one unified row-level training dataset.

## Acceptance checklist

1. Confirm original publisher, author, DOI/URL and version.
2. Read the dataset card, paper and licence.
3. Download the actual files and record checksums.
4. Inspect schema, label dictionary, units, dates and geographic coverage.
5. Check class balance, missing values, duplicates and suspicious synthetic patterns.
6. Verify disease labels and ground-truth collection process.
7. Keep original labels and create reviewed mappings when taxonomies differ.
8. Split by farm/plot/location/time to prevent leakage.
9. Do not join weather or soil records without defensible spatial and temporal keys.
10. Record download date, processing version and limitations.

## Data boundaries

PlantVillage and PlantDoc are image datasets and do not provide dependable matching soil/weather observations for every image. The ETH wheat dataset is valuable for longitudinal wheat research but cannot establish progression for all crops. The Zenodo candidate is the first source to inspect for tabular soil-weather-disease modelling; no performance claim should be made before validation.


## Context and evidence knowledge sources

- [Crop Disease Q&A (IXR)](https://huggingface.co/datasets/ixrbhii/crop-disease-qa): 9,076 question-answer records for 42 crops under CC BY 4.0. Its dataset card says 8,844 detailed records for 16 crops were authored from published extension material, while 26 additional crops have symptom descriptions only. The source documents are not bundled. Treat as a retrieval candidate; corroborate management and chemical claims with official regional sources.
- [CABI PlantwisePlus Knowledge Bank](https://plantwiseplusknowledgebank.org/): expert-authored technical factsheets, farmer factsheets and pest-management decision guides, including country-specific resources. Free access does not automatically mean bulk redistribution rights; check terms for each item.
- [ICAR-IASRI Rice and Maize Image Dataset](https://aikosh.indiaai.gov.in/home/datasets/details/crop_disease_and_insect_pest_image_dataset_for_rice_and_maize.html): official field-image candidate under the ICAR Data Use License. Download and inspect before use.
- [ICAR digital agricultural resources](https://icar.org.in/en/technologies-and-knowledge-resources): institutional crop knowledge portals and expert systems.
- [FAO IPM guidance (2025)](https://www.fao.org/science-technology-and-innovation/resources/publications/guidance-on-integrated-pest-management-for-the-world-s-major-crop-pests-and-diseases/en): global IPM context, not a substitute for crop-, disease- and region-specific instructions.



## High-priority multimodal context dataset: PlantExpertVQA

[PlantExpertVQA](https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA), DOI [10.57967/hf/9145](https://doi.org/10.57967/hf/9145), is a strong candidate for the synopsis' context-aware reasoning and evidence retrieval. Its paper and dataset card report 150,841 images, 765,186 image-grounded QA pairs, 38 crop species, 89 disease conditions and 203 structured disease knowledge cards. The cards include pathogen taxonomy, transmission, environmental risk factors, organ-specific symptoms, lookalike conditions, severity rubrics and management strategies. The dataset card reports CC BY 4.0 and image-level train/validation/test separation. Its authors report two-phase domain-expert review of QA records.

Use its structured disease knowledge cards as the primary candidate for RAG context and use the QA pairs for retrieval evaluation, not as 765,186 independent field observations. The paper notes the corpus was assembled from 45 open-source datasets. Before training or retrieval, inspect the downloaded files, card schema, source attribution and per-image provenance, and keep its predefined split boundaries intact.

This dataset is a stronger fit for contextual disease knowledge than a plain image-label dataset. It does not provide a universal, verified row-level soil/weather time series for all crops. Keep soil/weather context as separate, source-linked records until a defensible spatial and temporal join is available.

## PlantExpertVQA knowledge-card ingestion

The application initially ingests only the structured disease_kb/all_cards.jsonl file. It does not download the 150,841 images or 765,186 QA pairs.

Run in PowerShell:

    python scripts/download_plantexpertvqa_kb.py

The downloader checks for 203 JSON cards, records SHA-256 and writes a manifest beside the downloaded file. It refuses to overwrite an existing file unless --force is passed. Imported cards are source-linked crop/disease context. Every card is marked non-authorizing for treatment until independently reviewed against current local agricultural guidance. The dataset's reported expert review is preserved as provenance, but is not blanket authorization for pesticide instructions.

Chroma semantic retrieval can be enabled with CROP_DISEASE_RETRIEVAL_BACKEND=chroma after installing RAG dependencies. TF-IDF remains the lightweight default. Downloaded cards and Chroma index are runtime data and are not committed to Git.