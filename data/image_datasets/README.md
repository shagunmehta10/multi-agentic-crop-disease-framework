# Image dataset input folder

Place approved image datasets here on the backend runtime or mounted persistent storage.
Do not commit large image archives or private farm images to this repository.

The Vision Agent recursively reads: `jpg`, `jpeg`, `png`, and `webp` files.
A class-folder layout is recommended:

```text
data/image_datasets/
  Tomato___Early_blight/
    image_001.jpg
  Tomato___healthy/
    image_002.jpg
```

Folder names should follow the model's exact class names when using the existing
PlantVillage MobileNetV2 model. The current model has only been evaluated on its
PlantVillage held-out split; this folder layout does not make it field-validated.

Set `CROP_DISEASE_IMAGE_DATASET_DIR` to a mounted dataset directory when the
images are stored outside this repository. Keep the raw dataset's original
licence, attribution and provenance with the files.
