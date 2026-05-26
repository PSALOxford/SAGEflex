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
TOY_DATETIME = files("sageflex.data.validation").joinpath("toy_data")


class _DummyProvider(BaseEpisodeProvider):
    def __next__(self):
        return {"x": np.array([1.0], dtype=np.float32)}


def _copy_dataset(src_dir, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    with as_file(src_dir) as src_path:
        shutil.copytree(src_path, dst)
    return dst


def _load_resource_manifest(resource_path) -> dict:
    with as_file(resource_path) as local_manifest_path:
        return json.loads(Path(local_manifest_path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


def test_base_provider_iter_returns_self():
    provider = _DummyProvider()
    assert iter(provider) is provider


def test_grain_provider_is_base_provider_subclass():
    grain = GrainEpisodeProvider()
    assert isinstance(grain, BaseEpisodeProvider)


def test_resolve_time_axis_type_and_cadence_from_toy_index_manifest():
    manifest = _load_resource_manifest(TOY_INDEX / "manifest.json")
    time_axis_type, cadence = BaseEpisodeProvider.resolve_time_axis_type_and_cadence(
        manifest
    )
    assert time_axis_type == "index"
    assert cadence == 1


def test_resolve_time_axis_type_and_cadence_from_toy_datetime_manifest():
    manifest = _load_resource_manifest(TOY_DATETIME / "manifest.json")
    time_axis_type, cadence = BaseEpisodeProvider.resolve_time_axis_type_and_cadence(
        manifest
    )
    assert time_axis_type == "datetime"
    assert cadence == pd.Timedelta(minutes=30)


def test_resolve_time_axis_type_and_cadence_raises_for_unknown_type():
    manifest = {
        "time_axis": {"type": "custom_axis", "step": 1},
    }
    with pytest.raises(ValueError, match="Unsupported time_axis.type"):
        BaseEpisodeProvider.resolve_time_axis_type_and_cadence(manifest)


def test_resolve_time_axis_type_and_cadence_raises_when_index_step_missing():
    manifest = {"time_axis": {"type": "index"}}
    with pytest.raises(KeyError):
        BaseEpisodeProvider.resolve_time_axis_type_and_cadence(manifest)


def test_resolve_time_axis_type_and_cadence_raises_when_datetime_frequency_missing():
    manifest = {"time_axis": {"type": "datetime"}}
    with pytest.raises(KeyError):
        BaseEpisodeProvider.resolve_time_axis_type_and_cadence(manifest)


def test_normalize_time_index_index_axis_from_string_numbers():
    idx = pd.Index(["0", "1", "2"])
    out = BaseEpisodeProvider.normalize_time_index(idx, time_axis_type="index")
    assert list(out) == [0, 1, 2]
    assert pd.api.types.is_integer_dtype(out.dtype)


def test_normalize_time_index_datetime_axis_from_iso_strings():
    idx = pd.Index(["2026-01-01T00:00:00+00:00", "2026-01-01T00:30:00+00:00"])
    out = BaseEpisodeProvider.normalize_time_index(idx, time_axis_type="datetime")
    assert isinstance(out, pd.DatetimeIndex)
    assert out[1] - out[0] == pd.Timedelta(minutes=30)


def test_normalize_time_index_raises_for_invalid_index_values():
    idx = pd.Index(["a", "b"])
    with pytest.raises(Exception):
        BaseEpisodeProvider.normalize_time_index(idx, time_axis_type="index")


def test_normalize_time_index_raises_for_invalid_datetime_values():
    idx = pd.Index(["not-a-date", "still-not-a-date"])
    with pytest.raises(Exception):
        BaseEpisodeProvider.normalize_time_index(idx, time_axis_type="datetime")


def test_normalize_time_index_raises_for_unknown_axis_type():
    idx = pd.Index([0, 1, 2])
    with pytest.raises(ValueError, match="Unsupported time_axis.type"):
        BaseEpisodeProvider.normalize_time_index(idx, time_axis_type="bad_type")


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


def test_inmemory_provider_builds_episode_blocks_and_yields_batches(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_ok")

    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=123,
    )

    assert provider.num_episode_blocks > 0

    batch = next(iter(provider))

    assert set(batch.keys()) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "temperature",
    }
    for key, arr in batch.items():
        assert arr.shape == (1, 2, 4)
        assert np.isfinite(np.asarray(arr)).all()


def test_inmemory_provider_stop_iteration_when_batch_cannot_be_filled(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_stop")
    for csv_name in (
        "import_price.csv",
        "export_price.csv",
        "demand.csv",
        "solar.csv",
        "temperature.csv",
    ):
        csv_path = dataset / csv_name
        df = pd.read_csv(csv_path)
        # Keep only one contiguous episode window worth of rows.
        if "device_id" in df.columns:
            trimmed = (
                df.groupby("device_id", sort=False)
                .head(4)
                .reset_index(drop=True)
            )
        else:
            trimmed = df.head(4).reset_index(drop=True)
        trimmed.to_csv(csv_path, index=False)

    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=2,
        seed=0,
    )

    assert provider.num_episode_blocks == 1
    it = iter(provider)
    with pytest.raises(StopIteration):
        next(it)
