"""Tests for provider utilities and the in-memory episode iterator."""

from __future__ import annotations

from importlib.resources import as_file, files
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sageflex.data.grain_sources import GrainEpisodeDataSource
from sageflex.data.envs.generate_synthetic_6node_csv_data import (
    build_example_6_node_dataset,
)
from sageflex.data.providers import (
    BaseEpisodeProvider,
    GrainEpisodeProvider,
    InMemoryEpisodeProvider,
    _reshape_signal_with_device_axis,
    find_common_contiguous_blocks,
)
from sageflex.data.training_store import BuildTrainingStoreArgs, build_training_store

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


def test_grain_provider_is_base_provider_subclass(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_provider_base_type")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=2))
    grain = GrainEpisodeProvider(data_path=dataset, episodes_per_batch=1)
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


def test_inmemory_provider_splits_contiguous_ranges_into_fixed_windows(tmp_path: Path):
    del tmp_path
    dataset = Path("src/sageflex/data/envs/example_2_nodes_csv")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=24,
        episodes_per_batch=1,
        seed=123,
    )
    expected_windows = sum(
        (end - start) // provider.episode_length for start, end in provider.contiguous_blocks
    )
    assert provider.num_episode_blocks == expected_windows
    assert provider.num_episode_blocks > 1
    assert all((end - start) == provider.episode_length for start, end in provider.episode_blocks)


def test_inmemory_provider_yields_multiple_batches_per_epoch(tmp_path: Path):
    del tmp_path
    dataset = Path("src/sageflex/data/envs/example_2_nodes_csv")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=24,
        episodes_per_batch=1,
        seed=0,
    )
    it = iter(provider)
    first = next(it)
    second = next(it)
    assert first["demand"].shape == (1, 2, 24)
    assert second["demand"].shape == (1, 2, 24)


def test_inmemory_provider_num_devices_mismatch_raises(tmp_path: Path):
    del tmp_path
    dataset = Path("src/sageflex/data/envs/example_2_nodes_csv")
    with pytest.raises(ValueError, match="num_devices mismatch"):
        InMemoryEpisodeProvider(
            data_path=dataset,
            num_devices=1,
            episode_length=24,
            episodes_per_batch=1,
            seed=0,
        )


def test_inmemory_provider_new_epoch_reshuffles_order(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_shuffle")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=123,
    )
    order_epoch_1 = iter(provider)._split_orders["train"].copy()
    order_epoch_2 = iter(provider)._split_orders["train"].copy()
    if len(order_epoch_1) > 1:
        assert not np.array_equal(order_epoch_1, order_epoch_2)


def test_inmemory_provider_first_batch_block_changes_across_epochs(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_first_batch_shuffle")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=123,
    )
    order_epoch_1 = iter(provider)._split_orders["train"].copy()
    first_batch_epoch_1 = next(provider)
    order_epoch_2 = iter(provider)._split_orders["train"].copy()
    first_batch_epoch_2 = next(provider)

    if len(order_epoch_1) > 1 and not np.array_equal(order_epoch_1, order_epoch_2):
        first_block_1 = int(order_epoch_1[0])
        first_block_2 = int(order_epoch_2[0])
        assert first_block_1 != first_block_2
        assert not np.array_equal(
            np.asarray(first_batch_epoch_1["demand"]),
            np.asarray(first_batch_epoch_2["demand"]),
        )


def test_inmemory_provider_resamples_with_replacement_when_batch_exceeds_available_episodes(
    tmp_path: Path,
):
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
    batch = next(it)

    assert batch["demand"].shape[0] == 2
    assert batch["solar"].shape[0] == 2
    np.testing.assert_array_equal(np.asarray(batch["demand"][0]), np.asarray(batch["demand"][1]))
    np.testing.assert_array_equal(np.asarray(batch["solar"][0]), np.asarray(batch["solar"][1]))


def test_inmemory_provider_split_configuration_and_switching(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_splits")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        test_prop=0.25,
        validation_prop=0.25,
        seed=123,
    )
    total = (
        len(provider._split_epoch_blocks["train"])
        + len(provider._split_epoch_blocks["test"])
        + len(provider._split_epoch_blocks["validation"])
    )
    assert total == provider.num_episode_blocks

    provider.set_split("validation")
    if len(provider._split_epoch_blocks["validation"]) > 0:
        batch_val = next(iter(provider))
        assert batch_val["demand"].shape == (1, 2, 4)
    else:
        with pytest.raises(StopIteration):
            next(iter(provider))

    provider.set_split("test")
    if len(provider._split_epoch_blocks["test"]) > 0:
        batch_test = next(iter(provider))
        assert batch_test["demand"].shape == (1, 2, 4)
    else:
        with pytest.raises(StopIteration):
            next(iter(provider))


def test_inmemory_provider_get_normalization_stats_returns_expected_keys(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_stats")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=7,
    )
    stats = provider.get_normalization_stats("train")
    assert set(stats.keys()) == {
        "import_price_min",
        "import_price_max",
        "export_price_min",
        "export_price_max",
        "net_demand_min",
        "net_demand_max",
        "outdoor_temp_min",
        "outdoor_temp_max",
    }
    for value in stats.values():
        assert np.asarray(value).shape == (2,)


def test_inmemory_read_episode_by_block_id_contract_shape(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_read_episode_shape")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=11,
    )
    episode = provider.read_episode_by_block_id(0)
    assert set(episode.keys()) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "temperature",
    }
    for arr in episode.values():
        np_arr = np.asarray(arr)
        assert np_arr.ndim == 2
        assert np_arr.shape == (4, 2)
        assert np_arr.dtype == np.float32


def test_inmemory_provider_split_assignment_is_seed_deterministic(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_seed_deterministic")
    p1 = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=123,
    )
    p2 = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=123,
    )
    assert np.array_equal(p1._split_epoch_blocks["train"], p2._split_epoch_blocks["train"])
    assert np.array_equal(p1._split_epoch_blocks["test"], p2._split_epoch_blocks["test"])
    assert np.array_equal(
        p1._split_epoch_blocks["validation"], p2._split_epoch_blocks["validation"]
    )


def test_inmemory_provider_epoch_order_is_seed_deterministic_across_instances(
    tmp_path: Path,
):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_epoch_seed_deterministic")
    p1 = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=321,
    )
    p2 = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=321,
    )
    o1 = iter(p1)._split_orders["train"].copy()
    o2 = iter(p2)._split_orders["train"].copy()
    assert np.array_equal(o1, o2)


def test_inmemory_episode_reader_matches_grain_datasource_window_values(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_grain_parity")
    provider = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=7,
    )
    build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=dataset,
            test_prop=provider.test_prop,
            validation_prop=provider.validation_prop,
            seed=7,
            verify_samples=8,
        )
    )
    source = GrainEpisodeDataSource(dataset)
    block_id = 0
    ep_provider = provider.read_episode_by_block_id(block_id)
    ep_source = source[block_id]
    for key in ("import_price", "export_price", "demand", "solar"):
        assert ep_provider[key].shape == ep_source[key].shape
        assert np.allclose(ep_provider[key], ep_source[key], rtol=1e-6, atol=1e-6)
    assert ep_provider["temperature"].shape == ep_source["temperature"].shape
    assert ep_provider["temperature"].dtype == ep_source["temperature"].dtype


def test_grain_provider_yields_batches_from_artifacts(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_provider_ok")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=4))
    provider = GrainEpisodeProvider(
        data_path=dataset,
        episodes_per_batch=1,
        seed=5,
    )
    batch = next(iter(provider))
    assert set(batch.keys()) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "temperature",
    }
    for arr in batch.values():
        np_arr = np.asarray(arr)
        assert np_arr.ndim == 3
        assert np_arr.shape[0] == 1
        assert np_arr.shape[1] == provider.num_devices
        assert np_arr.shape[2] == provider.episode_length


def test_example_6_node_dataset_generator_writes_expected_files(tmp_path: Path):
    outdir = tmp_path / "example_6_nodes_csv"
    build_example_6_node_dataset(outdir)

    for filename in (
        "import_price.csv",
        "export_price.csv",
        "demand.csv",
        "solar.csv",
        "temperature.csv",
        "manifest.json",
        "agent_config.py",
        "README.md",
    ):
        assert (outdir / filename).is_file()


def test_grain_provider_resamples_with_replacement_when_batch_exceeds_available_episodes(
    tmp_path: Path,
):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_provider_repeat")
    for csv_name in (
        "import_price.csv",
        "export_price.csv",
        "demand.csv",
        "solar.csv",
        "temperature.csv",
    ):
        csv_path = dataset / csv_name
        df = pd.read_csv(csv_path)
        if "device_id" in df.columns:
            trimmed = (
                df.groupby("device_id", sort=False)
                .head(4)
                .reset_index(drop=True)
            )
        else:
            trimmed = df.head(4).reset_index(drop=True)
        trimmed.to_csv(csv_path, index=False)

    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=2))
    provider = GrainEpisodeProvider(
        data_path=dataset,
        episodes_per_batch=2,
        seed=5,
    )

    batch = next(iter(provider))

    assert batch["demand"].shape[0] == 2
    assert batch["solar"].shape[0] == 2
    np.testing.assert_array_equal(np.asarray(batch["demand"][0]), np.asarray(batch["demand"][1]))
    np.testing.assert_array_equal(np.asarray(batch["solar"][0]), np.asarray(batch["solar"][1]))


def test_grain_provider_missing_artifacts_has_clear_error(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_provider_missing")
    with pytest.raises(FileNotFoundError, match="build_training_store.py"):
        GrainEpisodeProvider(
            data_path=dataset,
            episodes_per_batch=1,
        )


def test_grain_provider_num_devices_and_episode_length_validation(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "grain_provider_validate")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=2))
    with pytest.raises(ValueError, match="num_devices mismatch"):
        GrainEpisodeProvider(data_path=dataset, episodes_per_batch=1, num_devices=999)
    with pytest.raises(ValueError, match="episode_length mismatch"):
        GrainEpisodeProvider(data_path=dataset, episodes_per_batch=1, episode_length=999)


def test_grain_and_inmemory_provider_split_counts_match(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_split_counts_parity")
    inmem = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        test_prop=0.25,
        validation_prop=0.25,
        seed=19,
    )
    build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=dataset,
            test_prop=0.25,
            validation_prop=0.25,
            seed=19,
            verify_samples=8,
        )
    )
    grain = GrainEpisodeProvider(
        data_path=dataset,
        episodes_per_batch=1,
        test_prop=0.25,
        validation_prop=0.25,
        seed=19,
    )
    for split in ("train", "test", "validation"):
        assert len(inmem._split_epoch_blocks[split]) == len(grain._split_epoch_blocks[split])


def test_grain_and_inmemory_provider_batch_contract_parity(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_batch_contract_parity")
    inmem = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        seed=29,
    )
    build_training_store(
        BuildTrainingStoreArgs(dataset_dir=dataset, test_prop=0.2, validation_prop=0.0, seed=29)
    )
    grain = GrainEpisodeProvider(
        data_path=dataset,
        episodes_per_batch=1,
        seed=29,
    )

    b_in = next(iter(inmem))
    b_gr = next(iter(grain))
    assert set(b_in.keys()) == set(b_gr.keys())
    for key in b_in:
        in_arr = np.asarray(b_in[key])
        gr_arr = np.asarray(b_gr[key])
        assert in_arr.shape == gr_arr.shape
        assert in_arr.dtype == gr_arr.dtype


def test_grain_provider_normalization_stats_contract(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_normalization_stats_contract")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=4))
    provider = GrainEpisodeProvider(data_path=dataset, episodes_per_batch=1, seed=41)
    stats = provider.get_normalization_stats("train")
    assert set(stats.keys()) == {
        "import_price_min",
        "import_price_max",
        "export_price_min",
        "export_price_max",
        "net_demand_min",
        "net_demand_max",
        "outdoor_temp_min",
        "outdoor_temp_max",
    }
    for value in stats.values():
        assert np.asarray(value).shape == (provider.num_devices,)


def test_grain_and_inmemory_provider_normalization_stats_parity(tmp_path: Path):
    dataset = _copy_dataset(
        TOY_INDEX, tmp_path, "provider_normalization_stats_parity"
    )
    inmem = InMemoryEpisodeProvider(
        data_path=dataset,
        num_devices=2,
        episode_length=4,
        episodes_per_batch=1,
        test_prop=0.25,
        validation_prop=0.25,
        seed=33,
    )
    build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=dataset,
            test_prop=0.25,
            validation_prop=0.25,
            seed=33,
            verify_samples=4,
        )
    )
    grain = GrainEpisodeProvider(
        data_path=dataset,
        episodes_per_batch=1,
        test_prop=0.25,
        validation_prop=0.25,
        seed=33,
    )

    for split in ("train", "test", "validation"):
        in_stats = inmem.get_normalization_stats(split)
        gr_stats = grain.get_normalization_stats(split)
        assert set(in_stats.keys()) == set(gr_stats.keys())
        for key in in_stats:
            in_arr = np.asarray(in_stats[key])
            gr_arr = np.asarray(gr_stats[key])
            assert in_arr.shape == gr_arr.shape
            assert in_arr.dtype == gr_arr.dtype
            np.testing.assert_allclose(in_arr, gr_arr, rtol=1e-6, atol=1e-6)


def test_grain_provider_epoch_order_is_seed_deterministic_across_instances(
    tmp_path: Path,
):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "provider_grain_epoch_seed_deterministic")
    build_training_store(BuildTrainingStoreArgs(dataset_dir=dataset, verify_samples=4, seed=77))
    p1 = GrainEpisodeProvider(data_path=dataset, episodes_per_batch=1, seed=77)
    p2 = GrainEpisodeProvider(data_path=dataset, episodes_per_batch=1, seed=77)
    o1 = iter(p1)._split_orders["train"].copy()
    o2 = iter(p2)._split_orders["train"].copy()
    assert np.array_equal(o1, o2)
