from io import BytesIO

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from crop_disease.services import image_dataset_bootstrap as bootstrap


def _jpeg_bytes():
    buffer = BytesIO()
    Image.new("RGB", (16, 16), (30, 140, 50)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_bootstrap_reads_only_matching_test_rows_from_hub_parquet(tmp_path, monkeypatch):
    parquet_path = tmp_path / "sample.parquet"
    image_bytes = _jpeg_bytes()
    schema = pa.schema([
        pa.field("image", pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ])),
        pa.field("class_label", pa.string()),
        pa.field("split", pa.string()),
    ])
    rows = [
        {"image": {"bytes": image_bytes, "path": "train.jpg"},
         "class_label": "Apple___Apple_scab", "split": "train"},
        {"image": {"bytes": image_bytes, "path": "test.jpg"},
         "class_label": "Apple___Apple_scab", "split": "test"},
        {"image": {"bytes": image_bytes, "path": "other.jpg"},
         "class_label": "Tomato___Late_blight", "split": "test"},
        {"image": {"bytes": image_bytes, "path": "third.jpg"},
         "class_label": "Strawberry___Leaf_scorch", "split": "test"},
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet_path)

    class FakeAPI:
        def list_repo_files(self, **kwargs):
            assert kwargs["revision"] == bootstrap.DATASET_REVISION
            return ["README.md", "data/train-00000-of-00001.parquet"]

    monkeypatch.setattr(bootstrap, "HfApi", FakeAPI)
    monkeypatch.setattr(
        bootstrap, "hf_hub_download",
        lambda **kwargs: str(parquet_path),
    )

    result = bootstrap.bootstrap_plantvillage_test_sample(
        tmp_path / "images",
        ["Apple___Apple_scab", "Tomato___Late_blight", "Strawberry___Leaf_scorch"],
        limit=3,
    )

    assert result["images_downloaded"] == 3
    assert result["class_names_matched"] == [
        "Apple___Apple_scab", "Strawberry___Leaf_scorch", "Tomato___Late_blight"
    ]
    assert result["class_count"] == 3
    assert result["crop_count"] == 3
    assert result["source_split"] == "test metadata field; only held-out rows are selected"
    assert (tmp_path / "images/Apple___Apple_scab/pv_test_000000.jpg").is_file()
    assert (tmp_path / "images/Strawberry___Leaf_scorch/pv_test_000001.jpg").is_file()
    assert (tmp_path / "images/Tomato___Late_blight/pv_test_000002.jpg").is_file()


def test_bootstrap_reports_missing_parquet_shards(tmp_path, monkeypatch):
    class FakeAPI:
        def list_repo_files(self, **kwargs):
            return ["README.md"]

    monkeypatch.setattr(bootstrap, "HfApi", FakeAPI)
    try:
        bootstrap.bootstrap_plantvillage_test_sample(
            tmp_path / "images", ["Apple___Apple_scab"], limit=1
        )
    except FileNotFoundError as exc:
        assert "No Parquet shards" in str(exc)
    else:
        raise AssertionError("Missing Parquet shard should fail with a clear diagnostic")


def test_dataset_discovery_round_robins_class_folders(tmp_path):
    from crop_disease.workflow import discover_dataset_images

    for label in ["Apple___Apple_scab", "Tomato___Late_blight", "Strawberry___Leaf_scorch"]:
        folder = tmp_path / label
        folder.mkdir()
        for index in range(3):
            (folder / f"image_{index}.jpg").write_bytes(b"image")

    selected = discover_dataset_images(tmp_path, limit=5)
    labels = [path.parent.name for path in selected]

    assert labels == [
        "Apple___Apple_scab",
        "Strawberry___Leaf_scorch",
        "Tomato___Late_blight",
        "Apple___Apple_scab",
        "Strawberry___Leaf_scorch",
    ]



def test_dataset_discovery_prioritizes_distinct_crop_families(tmp_path):
    from crop_disease.workflow import discover_dataset_images

    labels = [
        "Apple___Apple_scab",
        "Apple___Black_rot",
        "Apple___Cedar_apple_rust",
        "Blueberry___healthy",
        "Corn___Common_rust",
    ]
    for label in labels:
        folder = tmp_path / label
        folder.mkdir()
        (folder / "image.jpg").write_bytes(b"image")

    selected = discover_dataset_images(tmp_path, limit=3)
    crops = [path.parent.name.split("___", 1)[0] for path in selected]

    assert crops == ["Apple", "Blueberry", "Corn"]


def test_production_dataset_discovery_rejects_loose_unmanifested_images(tmp_path, monkeypatch):
    import crop_disease.workflow as workflow_module

    image = tmp_path / "Tomato___Late_blight" / "loose.jpg"
    image.parent.mkdir()
    image.write_bytes(b"not-an-approved-dataset-image")
    monkeypatch.setattr(workflow_module, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)

    assert workflow_module.discover_dataset_images() == []


def test_production_dataset_discovery_accepts_only_manifest_listed_plantvillage_files(tmp_path, monkeypatch):
    import json
    import crop_disease.workflow as workflow_module

    approved = tmp_path / "Tomato___Late_blight" / "pv_test_000001.jpg"
    unapproved = tmp_path / "Tomato___Late_blight" / "extra.jpg"
    approved.parent.mkdir()
    approved.write_bytes(b"approved test image")
    unapproved.write_bytes(b"unlisted image")
    manifest = {
        "dataset": bootstrap.DATASET_ID,
        "revision": bootstrap.DATASET_REVISION,
        "source_split": "test metadata field; only held-out rows are selected",
        "use": "research_prototype_smoke_test_only_not_independent_accuracy_validation",
        "selected_files": [str(approved)],
        "class_names_matched": ["Tomato___Late_blight"],
    }
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(workflow_module, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)

    assert workflow_module.discover_dataset_images() == [approved]


def test_production_dataset_discovery_rejects_manifest_with_missing_selected_file(tmp_path, monkeypatch):
    import json
    import crop_disease.workflow as workflow_module

    existing = tmp_path / "Tomato___Late_blight" / "present.jpg"
    existing.parent.mkdir()
    existing.write_bytes(b"present")
    missing = existing.parent / "missing.jpg"
    manifest = {
        "dataset": bootstrap.DATASET_ID,
        "revision": bootstrap.DATASET_REVISION,
        "source_split": "test metadata field; only held-out rows are selected",
        "use": "research_prototype_smoke_test_only_not_independent_accuracy_validation",
        "selected_files": [str(existing), str(missing)],
        "class_names_matched": ["Tomato___Late_blight"],
    }
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(workflow_module, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)

    assert workflow_module.discover_dataset_images() == []
