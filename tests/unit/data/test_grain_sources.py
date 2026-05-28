from __future__ import annotations

import shutil
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np
import pytest

from sageflex.data.grain_sources import GrainEpisodeDataSource
from sageflex.data.training_store import BuildTrainingStoreArgs, build_training_store


TOY_INDEX = files("sageflex.data.validation").joinpath("toy_data_index")


def _copy_dataset(src_dir, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    with as_file(src_dir) as src_path:
        shutil.copytree(src_path, dst)
    return dst


def test_grain_episode_data_source_reads_artifacts_lazily(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_ds_ok")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=4))

    source = GrainEpisodeDataSource(dataset)
    assert len(source) > 0

    # Ensure arrays are memory-mapped (disk-backed lazy reads).
    for arr in source.signal_arrays.values():
        assert isinstance(arr, np.memmap)
    assert isinstance(source.episode_windows, np.memmap)

    episode = source[0]
    assert set(episode.keys()) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "temperature",
    }
    for signal_name in ("import_price", "export_price", "demand", "solar"):
        assert episode[signal_name].ndim == 2
        assert episode[signal_name].shape[0] == source.episode_length
    assert episode["temperature"].ndim == 2
    assert episode["temperature"].shape == (source.episode_length, source.num_devices)


def test_grain_episode_data_source_index_bounds(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_ds_bounds")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=2))
    source = GrainEpisodeDataSource(dataset)

    with pytest.raises(IndexError):
        _ = source[len(source)]
    with pytest.raises(IndexError):
        _ = source[-1]


def test_grain_episode_data_source_missing_manifest_raises(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_ds_missing")
    with pytest.raises(FileNotFoundError, match="Artifacts manifest not found"):
        GrainEpisodeDataSource(dataset)
