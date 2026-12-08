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
        tmp_path / "images", ["Apple___Apple_scab"], limit=2
    )

    assert result["images_downloaded"] == 1
    assert result["class_names_matched"] == ["Apple___Apple_scab"]
    assert result["source_split"] == "test metadata field; only held-out rows are selected"
    assert (tmp_path / "images/Apple___Apple_scab/pv_test_000000.jpg").is_file()
    assert not (tmp_path / "images/Apple___Apple_scab/pv_test_000001.jpg").exists()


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
