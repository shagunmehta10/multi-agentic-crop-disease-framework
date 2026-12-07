import json

import numpy as np
import pytest
from PIL import Image

from crop_disease.services.plantdoc_evaluation import (
    classification_metrics,
    evaluate_plantdoc_records,
    load_coco_records,
)


class FakeModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.inputs = []

    def predict(self, batch, verbose=0):
        self.inputs.append(batch.copy())
        return np.asarray([self.outputs.pop(0)], dtype=np.float32)


def _fixture(root):
    (root / "annotations").mkdir(parents=True)
    (root / "plant_diseases" / "images").mkdir(parents=True)
    Image.new("RGB", (12, 10), (30, 140, 40)).save(root / "plant_diseases" / "images" / "leaf.jpg")
    Image.new("RGB", (12, 10), (90, 80, 20)).save(root / "plant_diseases" / "images" / "leaf2.jpg")
    coco = {
        "images": [
            {"id": 1, "file_name": "leaf.jpg"},
            {"id": 2, "file_name": "leaf2.jpg"},
            {"id": 3, "file_name": "missing.jpg"},
            {"id": 4, "file_name": "../escape.jpg"},
            {"id": 5, "file_name": "leaf.jpg"},
        ],
        "annotations": [
            {"image_id": 1, "category_id": 10},
            {"image_id": 2, "category_id": 10},
            {"image_id": 3, "category_id": 10},
            {"image_id": 4, "category_id": 10},
            {"image_id": 5, "category_id": 10},
            {"image_id": 5, "category_id": 11},
        ],
    }
    labelmap = [
        {"label_id": 10, "object_name": "Tomato___Early_blight"},
        {"label_id": 11, "object_name": "Tomato___healthy"},
        {"label_id": 0, "object_name": "background"},
    ]
    (root / "annotations" / "plant_diseases_instances_test.json").write_text(json.dumps(coco))
    (root / "plant_diseases" / "labelmap.json").write_text(json.dumps(labelmap))
    return root


def test_loads_coco_images_and_labelmap(tmp_path):
    root = _fixture(tmp_path)
    records, id_to_name, source_paths = load_coco_records(root)
    assert len(records) == 5
    assert id_to_name[10] == "Tomato___Early_blight"
    assert records[-1]["category_ids"] == {10, 11}
    assert set(source_paths) == {"annotations", "labelmap"}


def test_evaluates_only_mapped_single_label_images_and_counts_exclusions(tmp_path):
    root = _fixture(tmp_path)
    records, id_to_name, _ = load_coco_records(root)
    model = FakeModel([[0.9, 0.1], [0.2, 0.8]])
    result = evaluate_plantdoc_records(
        root=root,
        records=records,
        id_to_name=id_to_name,
        mapping={"Tomato___Early_blight": "tomato_blight"},
        class_names=["tomato_blight", "tomato_healthy"],
        model=model,
    )
    assert result["evaluated_images"] == 2
    assert result["mapped_source_label_counts"] == {"Tomato___Early_blight": 2}
    assert result["skipped_images"] == {
        "missing_or_unsafe_image_path": 2,
        "zero_or_multiple_labels": 1,
    }
    assert result["metrics"]["accuracy"] == 0.5
    assert result["metrics"]["macro_f1_supported_classes"] == pytest.approx(2 / 3, abs=1e-5)
    assert model.inputs[0].shape == (1, 224, 224, 3)
    assert float(model.inputs[0].min()) >= -1.0
    assert float(model.inputs[0].max()) <= 1.0


def test_metrics_report_per_class_confusion_and_supported_macro_average():
    result = classification_metrics([0, 0, 1], [0, 1, 1], ["a", "b", "c"])
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]
    assert result["per_class"]["a"]["support"] == 2
    assert result["per_class"]["b"]["support"] == 1
    assert result["per_class"]["c"]["support"] == 0
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["macro_f1_supported_classes"] == pytest.approx(2 / 3)


def test_rejects_mapping_to_unknown_model_class(tmp_path):
    root = _fixture(tmp_path)
    records, id_to_name, _ = load_coco_records(root)
    with pytest.raises(ValueError, match="mapping_targets_absent"):
        evaluate_plantdoc_records(
            root=root, records=records, id_to_name=id_to_name,
            mapping={"Tomato___Early_blight": "not_a_model_class"},
            class_names=["tomato_blight"], model=FakeModel([[1.0]]),
        )


def test_rejects_mapping_source_not_in_plantdoc_labelmap(tmp_path):
    root = _fixture(tmp_path)
    records, id_to_name, _ = load_coco_records(root)
    with pytest.raises(ValueError, match="mapping_sources_absent"):
        evaluate_plantdoc_records(
            root=root, records=records, id_to_name=id_to_name,
            mapping={"made_up_label": "tomato_blight"},
            class_names=["tomato_blight"], model=FakeModel([[1.0]]),
        )


def test_rejects_empty_evaluable_subset(tmp_path):
    root = _fixture(tmp_path)
    records, id_to_name, _ = load_coco_records(root)
    with pytest.raises(ValueError, match="no_evaluable_plantdoc_images"):
        evaluate_plantdoc_records(
            root=root,
            records=[{"image": {"id": 99, "file_name": "unused.jpg"}, "category_ids": set()}],
            id_to_name=id_to_name,
            mapping={"Tomato___Early_blight": "tomato_blight"},
            class_names=["tomato_blight"], model=FakeModel([]),
        )


def test_rejects_parent_directory_image_reference_even_if_basename_exists(tmp_path):
    root = _fixture(tmp_path)
    outside = tmp_path.parent / "escape.jpg"
    Image.new("RGB", (12, 10), (1, 2, 3)).save(outside)
    (root / "plant_diseases" / "images" / "escape.jpg").write_bytes(outside.read_bytes())
    records, id_to_name, _ = load_coco_records(root)
    records = [{
        "image": {"id": 77, "file_name": "../escape.jpg"},
        "category_ids": {10},
    }]
    with pytest.raises(ValueError, match="no_evaluable_plantdoc_images"):
        evaluate_plantdoc_records(
            root=root, records=records, id_to_name=id_to_name,
            mapping={"Tomato___Early_blight": "tomato_blight"},
            class_names=["tomato_blight"], model=FakeModel([]),
        )
