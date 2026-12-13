# Active dataset and evidence sources

This document describes only the sources used by the current AgroMind workflow. Research candidates that are not part of prediction are intentionally excluded from the active source register.

## Prediction dataset

| Source | Purpose | Active use |
|---|---|---|
| PlantVillage color dataset | Image labels for the existing MobileNetV2 model | Prediction classes and held-out smoke-test images |

The classifier was trained using the PlantVillage color configuration from [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage). The backend provisions a small, version-pinned held-out smoke-test subset from [geraldmc/plantvillage-tiny](https://huggingface.co/datasets/geraldmc/plantvillage-tiny), which is a PlantVillage-derived subset. Its manifest records the exact dataset revision, test split, class names and selected file paths. It is a runtime smoke-test sample, not an independent validation dataset and not a source for new model training.

Only files listed in a valid dataset manifest are accepted by the production prediction workflow. Loose files, unknown class folders and unregistered datasets are ignored.

## Agricultural evidence references

| Source | Purpose | Restriction |
|---|---|---|
| [ICAR](https://icar.gov.in/) | Indian agricultural research and extension information | Check each publication's scope and reuse terms. |
| [CABI PlantwisePlus Knowledge Bank](https://plantwiseplusknowledgebank.org/) | Crop and disease factsheets and management guidance | Use individually reviewed, accessible records; check reuse rights per item. |

These are evidence references, not image datasets and not model-training inputs. A source may support a treatment safety review only when its crop, disease, region, review status and treatment authorization all match the case.

## Explicitly out of scope

PlantDoc, ETH wheat time-series, PlantExpertVQA, IXR Crop Disease Q&A, unverified soil/weather datasets, general data portals, and external weather APIs are not loaded by the active prediction workflow. They must not appear as active prediction datasets or be used to generate model predictions.

## Limitations

- PlantVillage contains controlled-background leaf images and does not represent every field condition.
- The current model supports only its 38 configured PlantVillage classes.
- A held-out PlantVillage test sample does not establish field accuracy.
- PlantVillage does not provide matched farm-level weather or soil observations.
- Dataset similarity alone cannot authorize a treatment recommendation.
