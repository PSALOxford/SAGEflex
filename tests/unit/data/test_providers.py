"""Tests for provider utilities and the in-memory episode iterator."""

from __future__ import annotations

from importlib.resources import as_file, files
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sageflex.data.providers import (
    BaseEpisodeProvider,
    GrainEpisodeProvider,
    InMemoryEpisodeProvider,
    _reshape_signal_with_device_axis,
    find_common_contiguous_blocks,
)

TOY_INDEX = files("sageflex.data.validation").joinpath("toy_data_index")


class _DummyProvider(BaseEpisodeProvider):
    def __next__(self):
        return {"x": np.array([1.0], dtype=np.float32)}


def _copy_dataset(src_dir, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    with as_file(src_dir) as src_path:
        shutil.copytree(src_path, dst)
    return dst


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _prepare_provider_compatible_manifest(dataset: Path) -> None:
    """Add temporary split-price mapping entries expected by current provider code."""
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    signal_mappings = dict(manifest["signal_mappings"])
    for signal in ["demand", "solar", "temperature"]:
        if signal in signal_mappings:
            signal_mappings[signal]["time_col"] = "time"
            signal_mappings[signal]["device_id_col"] = "device_id"
    signal_mappings["import_price"] = {
        "time_col": "time",
        "device_id_col": "device_id",
    }
    signal_mappings["export_price"] = {
        "time_col": "time",
        "device_id_col": "device_id",
    }
    manifest["signal_mappings"] = signal_mappings
    _write_json(manifest_path, manifest)


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


def test_base_provider_iter_returns_self():
    provider = _DummyProvider()
    assert iter(provider) is provider


def test_grain_provider_is_base_provider_subclass():
    grain = GrainEpisodeProvider()
    assert isinstance(grain, BaseEpisodeProvider)


# ---------------------------------------------------------------------------
# Reshape helper
# ---------------------------------------------------------------------------


def test_reshape_signal_with_device_axis_pivots_long_to_wide():
    df = pd.DataFrame(
        {
            "time": [0, 1, 2, 0, 1, 2],
            "device_id": ["d0", "d0", "d0", "d1", "d1", "d1"],
            "demand": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    out = _reshape_signal_with_device_axis(
        name="demand",
        df=df,
        time_col="time",
        device_col="device_id",
    )

    assert list(out.index) == [0, 1, 2]
    assert list(out.columns) == ["d0", "d1"]
    assert float(out.loc[1, "d1"]) == 5.0


def test_reshape_signal_with_device_axis_rejects_multiple_value_cols():
    df = pd.DataFrame(
        {
            "time": [0, 1],
            "device_id": ["d0", "d0"],
            "v1": [1.0, 2.0],
            "v2": [3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match="multiple value columns"):
        _reshape_signal_with_device_axis(
            name="price",
            df=df,
            time_col="time",
            device_col="device_id",
        )


# ---------------------------------------------------------------------------
# Contiguous block helper
# ---------------------------------------------------------------------------


def test_find_common_contiguous_blocks_index_axis():
    idx_a = pd.Index([0, 1, 2, 4, 5, 6, 7])
    idx_b = pd.Index([0, 1, 2, 3, 4, 5, 6, 7])

    shared, blocks = find_common_contiguous_blocks(
        time_cols=[idx_a, idx_b],
        cadence=1,
        min_episode_length=3,
    )

    assert list(shared) == [0, 1, 2, 4, 5, 6, 7]
    assert blocks == [(0, 3), (3, 7)]


def test_find_common_contiguous_blocks_datetime_axis():
    base = pd.date_range("2026-01-01", periods=6, freq="30min")
    idx_a = pd.DatetimeIndex(base)
    idx_b = pd.DatetimeIndex(base.delete(3))

    shared, blocks = find_common_contiguous_blocks(
        time_cols=[idx_a, idx_b],
        cadence=pd.Timedelta(minutes=30),
        min_episode_length=2,
    )

    assert len(shared) == 5
    assert blocks == [(0, 3), (3, 5)]


# ---------------------------------------------------------------------------
# InMemoryEpisodeProvider behavior
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "InMemoryEpisodeProvider currently mixes canonicalized DataFrame columns "
        "with manifest source-column names during reshape."
    ),
)
def test_inmemory_provider_builds_episode_blocks_and_yields_batches(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_ok")
    _prepare_provider_compatible_manifest(dataset)

    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=123,
    )

    assert provider.num_episode_blocks > 0

    batch = next(iter(provider))

    assert set(batch.keys()) == {"import_price", "export_price", "demand", "solar"}
    for key, arr in batch.items():
        assert arr.shape == (1, 2, 4)
        assert np.isfinite(np.asarray(arr)).all()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "InMemoryEpisodeProvider currently mixes canonicalized DataFrame columns "
        "with manifest source-column names during reshape."
    ),
)
def test_inmemory_provider_stop_iteration_when_batch_cannot_be_filled(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_stop")
    _prepare_provider_compatible_manifest(dataset)

    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=2,
        seed=0,
    )

    it = iter(provider)
    # Consume one batch if possible, then expect natural StopIteration when exhausted.
    try:
        next(it)
    except StopIteration:
        pytest.skip("Dataset too small for one full batch with current block partitioning")

    with pytest.raises(StopIteration):
        while True:
            next(it)
