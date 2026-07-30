from __future__ import annotations

import hashlib
import json
import shutil
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sageflex.data import training_store as ts
from sageflex.data.training_store import (
    BuildTrainingStoreArgs,
    _compute_normalization_stats,
    _normalize_index_for_storage,
    _resolve_device_ids,
    _sha256_file,
    _verify_integrity,
    build_training_store,
    load_and_validate_artifacts_manifest,
    validate_artifacts_manifest,
)


TOY_INDEX = files("sageflex.data.validation").joinpath("toy_data_index")


def _copy_dataset(src_dir, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    with as_file(src_dir) as src_path:
        shutil.copytree(src_path, dst)
    return dst


def test_build_training_store_writes_expected_files(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "training_store_ok")
    out_dir = build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=dataset,
            test_prop=0.25,
            validation_prop=0.25,
            seed=123,
            verify_samples=8,
        )
    )

    assert out_dir.exists()
    manifest_path = out_dir / "artifacts.manifest.json"
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "training-store-0.1"
    assert manifest["dataset_id"] == "toy_multifile_index_v0_1"
    assert manifest["time_axis"]["type"] == "index"
    assert manifest["num_devices"] > 0
    assert manifest["num_timesteps"] > 0
    loaded = load_and_validate_artifacts_manifest(manifest_path)
    assert loaded["schema_version"] == "training-store-0.1"

    for signal in ("import_price", "export_price", "demand", "solar", "temperature"):
        path = out_dir / "signals" / f"{signal}.npy"
        assert path.exists()
        arr = np.load(path)
        if signal == "temperature":
            assert arr.ndim == 1
        else:
            assert arr.ndim == 2
            assert arr.shape[1] == manifest["num_devices"]

    shared = np.load(out_dir / "index" / "shared_time_index.npy")
    windows = np.load(out_dir / "index" / "episode_windows.npy")
    assert shared.shape[0] == manifest["num_timesteps"]
    assert windows.ndim == 2
    assert windows.shape[1] == 2
    assert np.all(
        windows[:, 1] - windows[:, 0] == manifest["episode_windows"]["episode_length"]
    )

    stats = np.load(out_dir / "stats" / "normalization_stats.npz")
    assert len(stats.files) == 24
    assert "train.import_price_min" in stats.files
    assert "test.net_demand_max" in stats.files
    assert "validation.outdoor_temp_min" in stats.files


def test_build_training_store_custom_output_dir(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "training_store_custom_out")
    custom_out = tmp_path / "my_store"
    out_dir = build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=dataset,
            output_dir=custom_out,
            verify_samples=4,
        )
    )
    assert out_dir == custom_out.resolve()
    assert (custom_out / "artifacts.manifest.json").exists()


def test_validate_artifacts_manifest_rejects_missing_required_key():
    bad_manifest = {"schema_version": "training-store-0.1"}
    with pytest.raises(ValueError, match="Invalid artifacts manifest"):
        validate_artifacts_manifest(bad_manifest)


def test_load_and_validate_artifacts_manifest_rejects_invalid_json(tmp_path: Path):
    manifest_path = tmp_path / "artifacts.manifest.json"
    manifest_path.write_text(
        '{"schema_version":"training-store-0.1"}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid artifacts manifest"):
        load_and_validate_artifacts_manifest(manifest_path)


def test_normalize_index_for_storage_datetime_tz_converts_to_utc_naive():
    idx = pd.DatetimeIndex(["2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00"])
    out = _normalize_index_for_storage(idx)
    assert str(out.dtype) == "datetime64[ns]"
    assert out.shape == (2,)


def test_normalize_index_for_storage_index_values_casts_int64():
    idx = pd.Index(["1", "2", "3"])
    out = _normalize_index_for_storage(idx)
    assert out.dtype == np.int64
    assert out.tolist() == [1, 2, 3]


def test_resolve_device_ids_rejects_mismatch():
    times = pd.Index([0, 1])
    wide_frames = {
        "import_price": pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=times),
        "export_price": pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=times),
        "demand": pd.DataFrame({"a": [1.0, 2.0], "x": [3.0, 4.0]}, index=times),
        "solar": pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=times),
        "temperature": pd.DataFrame({"temperature": [10.0, 11.0]}, index=times),
    }
    with pytest.raises(ValueError, match="Device ID mismatch"):
        _resolve_device_ids(wide_frames)


def test_verify_integrity_raises_on_mismatch():
    shared_index = pd.Index([0, 1, 2])
    device_ids = ["a", "b"]
    wide_frames = {
        "import_price": pd.DataFrame(
            {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}, index=shared_index
        ),
        "export_price": pd.DataFrame(
            {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}, index=shared_index
        ),
        "demand": pd.DataFrame(
            {"a": [4.0, 5.0, 6.0], "b": [4.0, 5.0, 6.0]}, index=shared_index
        ),
        "solar": pd.DataFrame(
            {"a": [1.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0]}, index=shared_index
        ),
        "temperature": pd.DataFrame(
            {"temperature": [8.0, 9.0, 10.0]}, index=shared_index
        ),
    }
    signal_arrays = {
        "import_price": np.asarray(
            [[1.0, 1.0], [2.0, 2.0], [99.0, 3.0]], dtype=np.float32
        ),
        "export_price": np.asarray(
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32
        ),
        "demand": np.asarray([[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]], dtype=np.float32),
        "solar": np.asarray([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        "temperature": np.asarray([8.0, 9.0, 10.0], dtype=np.float32),
    }
    with pytest.raises(ValueError, match="Integrity check failed"):
        _verify_integrity(
            signal_arrays=signal_arrays,
            wide_frames=wide_frames,
            shared_index=shared_index,
            device_ids=device_ids,
            samples_per_signal=100,
            seed=7,
        )


def test_compute_normalization_stats_empty_splits_return_defaults():
    signal_arrays = {
        "import_price": np.asarray([[1.0, 2.0]], dtype=np.float32),
        "export_price": np.asarray([[1.0, 2.0]], dtype=np.float32),
        "demand": np.asarray([[3.0, 4.0]], dtype=np.float32),
        "solar": np.asarray([[1.0, 1.5]], dtype=np.float32),
        "temperature": np.asarray([9.0], dtype=np.float32),
    }
    split_blocks = {
        "train": np.asarray([], dtype=np.int32),
        "test": np.asarray([], dtype=np.int32),
        "validation": np.asarray([], dtype=np.int32),
    }
    stats = _compute_normalization_stats(
        signal_arrays=signal_arrays,
        split_blocks=split_blocks,
        episode_windows=np.asarray([[0, 1]], dtype=np.int64),
        num_devices=2,
    )
    assert np.allclose(stats["train.import_price_min"], [0.0, 0.0])
    assert np.allclose(stats["train.import_price_max"], [1.0, 1.0])
    assert np.allclose(stats["validation.outdoor_temp_max"], [1.0, 1.0])


def test_compute_normalization_stats_non_empty_split_values():
    signal_arrays = {
        "import_price": np.asarray([[1.0, 5.0], [3.0, 2.0]], dtype=np.float32),
        "export_price": np.asarray([[0.5, 4.0], [1.5, 3.0]], dtype=np.float32),
        "demand": np.asarray([[6.0, 7.0], [8.0, 9.0]], dtype=np.float32),
        "solar": np.asarray([[1.0, 2.0], [2.0, 3.0]], dtype=np.float32),
        "temperature": np.asarray([10.0, 12.0], dtype=np.float32),
    }
    split_blocks = {
        "train": np.asarray([0], dtype=np.int32),
        "test": np.asarray([], dtype=np.int32),
        "validation": np.asarray([], dtype=np.int32),
    }
    stats = _compute_normalization_stats(
        signal_arrays=signal_arrays,
        split_blocks=split_blocks,
        episode_windows=np.asarray([[0, 2]], dtype=np.int64),
        num_devices=2,
    )
    assert np.allclose(stats["train.import_price_min"], [1.0, 2.0])
    assert np.allclose(stats["train.import_price_max"], [3.0, 5.0])
    assert np.allclose(stats["train.net_demand_min"], [5.0, 5.0])
    assert np.allclose(stats["train.net_demand_max"], [6.0, 6.0])
    assert np.allclose(stats["train.outdoor_temp_min"], [10.0, 10.0])
    assert np.allclose(stats["train.outdoor_temp_max"], [12.0, 12.0])


def test_sha256_file_matches_known_hash(tmp_path: Path):
    path = tmp_path / "small.txt"
    # path.write_text("sageflex\n", encoding="utf-8")
    path.write_bytes(b"sageflex\n")
    digest = _sha256_file(path)
    assert digest == hashlib_sha256_hex("sageflex\n")


def hashlib_sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
