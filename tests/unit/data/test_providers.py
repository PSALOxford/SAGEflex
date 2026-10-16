from __future__ import annotations

import copy
from dataclasses import asdict, replace
import gc
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from threading import Event, Thread
import weakref

import numpy as np
import pandas as pd
import pytest

import sageflex.data.profile_cache as profile_cache_module
import sageflex.data.profile_source as profile_source_module
import sageflex.data.providers as providers_module
from sageflex.data.providers import BaseEpisodeProvider, GrainEpisodeProvider
from sageflex.data.scenario import DatasetIdentity, EpisodeScheduleSnapshot
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.errors import DatasetSplitAccessError


GROUP_SCHEMAS = {
    "agent": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh",
    },
    "demand": {"demand": "demand__unitless"},
    "solar": {"solar": "solar__unitless"},
    "heat_pump": {"outdoor_temp": "outdoor_temp__degC"},
}
_SIGNAL_OFFSETS = {
    "import_price": 0.0,
    "export_price": 10.0,
    "demand": 20.0,
    "solar": 30.0,
    "outdoor_temp": 40.0,
}

ProviderConfig = tuple[
    list[dict],
    dict[str, object],
]


def _agents() -> list[dict]:
    """Return data-backed and static devices interleaved in global order."""
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "battery"},
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar",
                    "peak_power_kW": 3.0,
                },
                {"type": "heat_pump", "device_name": "heat_pump"},
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "gen", "device_name": "generator"},
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 5.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar",
                    "peak_power_kW": 2.0,
                },
                {"type": "battery", "device_name": "battery"},
                {"type": "heat_pump", "device_name": "heat_pump"},
            ],
        },
    ]


def _write_profile_csv(
    path: Path,
    *,
    id_column: str,
    schema: dict[str, str],
    source_values: dict[str, float],
    num_steps: int,
) -> None:
    rows: list[dict[str, float | int | str]] = []
    for source_id, base_value in source_values.items():
        for time_idx in range(num_steps):
            row: dict[str, float | int | str] = {
                "time_idx": time_idx,
                id_column: source_id,
            }
            for signal_name, column_name in schema.items():
                value = base_value + _SIGNAL_OFFSETS[signal_name] + time_idx
                if signal_name in {"demand", "solar"}:
                    value /= 1000.0
                row[column_name] = value
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_config(tmp_path: Path, *, num_steps: int = 12) -> ProviderConfig:
    agent_path = tmp_path / "agent.csv"
    demand_path = tmp_path / "demand.csv"
    solar_path = tmp_path / "solar.csv"
    heat_pump_path = tmp_path / "heat_pump.csv"

    _write_profile_csv(
        agent_path,
        id_column="agent_id",
        schema=GROUP_SCHEMAS["agent"],
        source_values={"tariff_z": 200.0, "tariff_a": 100.0},
        num_steps=num_steps,
    )
    _write_profile_csv(
        demand_path,
        id_column="device_id",
        schema=GROUP_SCHEMAS["demand"],
        source_values={"demand_z": 400.0, "demand_a": 300.0},
        num_steps=num_steps,
    )
    _write_profile_csv(
        solar_path,
        id_column="device_id",
        schema=GROUP_SCHEMAS["solar"],
        source_values={"solar_z": 150.0, "solar_a": 50.0},
        num_steps=num_steps,
    )
    _write_profile_csv(
        heat_pump_path,
        id_column="device_id",
        schema=GROUP_SCHEMAS["heat_pump"],
        source_values={"hp_z": -20.0, "hp_a": -30.0},
        num_steps=num_steps,
    )
    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": "provider-test-data",
        "time_axis": {
            "column": "time_idx",
            "step": 1,
            "interval_seconds": 900,
        },
        "groups": {
            group_name: {
                "file": f"{group_name}.csv",
                "id_column": (
                    "agent_id" if group_name == "agent" else "device_id"
                ),
                "signals": schema,
            }
            for group_name, schema in GROUP_SCHEMAS.items()
        },
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    (tmp_path / "data-plan.json").write_text(
        json.dumps({"schema_version": "provider-test-fixture"}),
        encoding="utf-8",
    )
    return (
        _agents(),
        {
            "path": tmp_path,
            "assignment": {
                "agents": "unique",
                "devices": {
                    "demand": "unique",
                    "solar": "shared",
                    "heat_pump": "shared",
                },
                "network": {},
            },
            "assignment_seed": 7,
        },
    )


@pytest.fixture
def mixed_config(tmp_path: Path) -> ProviderConfig:
    return _make_config(tmp_path)


def _build_provider(
    mixed_config: ProviderConfig,
    *,
    data_storage: str = "memory",
    num_parallel_envs: int = 2,
) -> GrainEpisodeProvider:
    agent_configs, profile_assignments = mixed_config
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=num_parallel_envs,
        test_fraction=0.0,
        validation_fraction=0.0,
        seed=7,
        data_storage=data_storage,
    )


def _assert_same_tree_and_values(left: dict, right: dict) -> None:
    assert set(left) == set(right)
    for group_name in left:
        assert set(left[group_name]) == set(right[group_name])
        for signal_name in left[group_name]:
            np.testing.assert_array_equal(
                np.asarray(left[group_name][signal_name]),
                np.asarray(right[group_name][signal_name]),
            )


def test_scenario_source_get_step_and_contiguous_window(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config)
    try:
        episode = provider.get_episode(split="train", index=0)
        episode_step = episode.step(1)
        assert episode.metadata.timeline_end == 3
        assert episode_step["agent"]["import_price"].shape == (2,)
        assert episode_step["agent"]["import_price"].dtype == np.float32

        batch = provider.contiguous(split="train", start=0, count=3)
        assert len(batch.metadata) == 3
        assert batch.profiles["agent"]["import_price"].shape == (3, 2, 4)
        assert batch.step(2)["agent"]["import_price"].shape == (3, 2)
        for previous, current in zip(
            batch.metadata, batch.metadata[1:], strict=False
        ):
            assert (
                current.timeline_start
                == previous.timeline_end + previous.manifest_step
            )

        with pytest.raises(IndexError, match="exceeds"):
            provider.contiguous(split="train", start=2, count=2)
        with pytest.raises(IndexError, match="outside"):
            episode.step(4)
    finally:
        provider.close()


def test_contiguous_windows_respect_independent_source_segments(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path, num_steps=16)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["time_axis"]["independent_segment_seconds"] = 8 * 900
    manifest["time_axis"]["step"] = 15
    manifest_path.write_text(json.dumps(manifest))
    # Boundaries are physical durations from the first row, not time_idx zero.
    for csv_path in tmp_path.glob("*.csv"):
        frame = pd.read_csv(csv_path)
        frame["time_idx"] = 100 + 15 * frame["time_idx"]
        frame.to_csv(csv_path, index=False)

    for _ in range(2):  # Cold cache and reused cache preserve the same boundary.
        provider = _build_provider(config)
        try:
            episodes = [provider.get_episode(split="train", index=i) for i in range(4)]
            assert [
                episode.metadata.independent_segment_id for episode in episodes
            ] == [0, 0, 1, 1]
            window = provider.contiguous(split="train", start=0, count=2)
            assert len(window.metadata) == 2
            assert window.metadata[0].timeline_start == 100
            with pytest.raises(ValueError, match="independent source segments"):
                provider.contiguous(split="train", start=1, count=2)
            # Ordinary episode iteration still includes both independent segments.
            batches = provider.batches(
                split="train", batch_size=4, seed=0, shuffle=False, repeat=False,
            )
            try:
                assert [
                    row.independent_segment_id for row in next(batches).metadata
                ] == [0, 0, 1, 1]
            finally:
                batches.close()
        finally:
            provider.close()


def _copy_dataset(source: Path, destination: Path) -> ProviderConfig:
    destination.mkdir()
    for config_source_path in source.iterdir():
        if config_source_path.is_file():
            shutil.copyfile(config_source_path, destination / config_source_path.name)
    return (
        _agents(),
        {
            "path": destination,
            "assignment": {
                "agents": "unique",
                "devices": {
                    "demand": "unique",
                    "solar": "shared",
                    "heat_pump": "shared",
                },
                "network": {},
            },
            "assignment_seed": 7,
        },
    )


@pytest.mark.parametrize("num_parallel_envs", [2, 5])
def test_compact_batches_are_nested_fixed_size_and_infinite(
    mixed_config: ProviderConfig,
    num_parallel_envs: int,
) -> None:
    provider = _build_provider(
        mixed_config,
        num_parallel_envs=num_parallel_envs,
    )
    try:
        iterator = iter(provider)
        for _ in range(5):
            batch = next(iterator)
            assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
            assert set(batch["agent"]) == {
                "import_price",
                "export_price",
            }
            assert set(batch["demand"]) == {"demand"}
            assert set(batch["solar"]) == {"solar"}
            assert set(batch["heat_pump"]) == {"outdoor_temp"}

            expected_shapes = {
                ("agent", "import_price"): (num_parallel_envs, 2, 4),
                ("agent", "export_price"): (num_parallel_envs, 2, 4),
                ("demand", "demand"): (num_parallel_envs, 2, 4),
                ("solar", "solar"): (num_parallel_envs, 1, 4),
                ("heat_pump", "outdoor_temp"): (
                    num_parallel_envs,
                    1,
                    4,
                ),
            }
            for (group_name, signal_name), expected_shape in expected_shapes.items():
                values = batch[group_name][signal_name]
                assert values.dtype == np.float32
                assert values.shape == expected_shape

        assert provider.num_agents == 2
        assert provider.num_devices == 9
        assert provider.interval_seconds == 900
        assert provider.agent_signature == ("home_0", "home_1")
        assert provider.device_signature == (
            ("home_0", "battery", "battery", 1.0),
            ("home_0", "demand", "demand", 4.0),
            ("home_0", "solar", "solar", 3.0),
            ("home_0", "heat_pump", "heat_pump", 1.0),
            ("home_1", "generator", "gen", 1.0),
            ("home_1", "demand", "demand", 5.0),
            ("home_1", "solar", "solar", 2.0),
            ("home_1", "battery", "battery", 1.0),
            ("home_1", "heat_pump", "heat_pump", 1.0),
        )
        np.testing.assert_array_equal(
            provider.profile_plan.group("agent").source_rows,
            np.asarray([0, 1], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            provider.profile_plan.group("demand").target_indices,
            np.asarray([1, 5], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            provider.profile_plan.group("solar").target_indices,
            np.asarray([2, 6], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            provider.profile_plan.group("heat_pump").target_indices,
            np.asarray([3, 8], dtype=np.int32),
        )
        assert set(provider.profile_plan.group_names).isdisjoint({"battery", "gen"})
        assert all(
            mapping_name not in group_signals
            for group_signals in batch.values()
            for mapping_name in (
                "device_indices",
                "source_indices",
                "source_ids",
            )
        )
    finally:
        provider.close()


def test_batch_larger_than_split_reads_every_episode_before_repeating(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config, num_parallel_envs=5)
    try:
        batch = next(iter(provider))
        # Three four-step episodes exist, so one five-row batch contains all
        # episode starts before the fixed shuffled cycle repeats.
        episode_starts = np.asarray(batch["demand"]["demand"])[:, 0, 0]
        np.testing.assert_allclose(
            np.unique(episode_starts),
            np.asarray([0.32, 0.324, 0.328], dtype=np.float32),
        )
    finally:
        provider.close()


def test_iterator_repeats_one_shuffled_split_cycle(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config, num_parallel_envs=2)
    try:
        iterator = iter(provider)
        first_cycle = [
            np.asarray(next(iterator)["demand"]["demand"])
            for _ in range(3)
        ]
        second_cycle = [
            np.asarray(next(iterator)["demand"]["demand"])
            for _ in range(3)
        ]

        for first_batch, repeated_batch in zip(
            first_cycle,
            second_cycle,
            strict=True,
        ):
            np.testing.assert_array_equal(first_batch, repeated_batch)
    finally:
        provider.close()


def test_episode_batch_metadata_matches_rows_across_repeats(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config, num_parallel_envs=5)
    iterator = provider.batches(
        split="train",
        batch_size=5,
        seed=13,
        shuffle=False,
        repeat=True,
    )
    try:
        batch = next(iterator)
        split_ids = provider.get_split_episode_ids("train")
        expected_ids = split_ids + split_ids[:2]

        assert tuple(
            metadata.source_block_id for metadata in batch.metadata
        ) == expected_ids
        assert len(batch.metadata) == 5
        demand_starts = np.asarray(batch.profiles["demand"]["demand"])[
            :, 0, 0
        ]
        for row, metadata in enumerate(batch.metadata):
            assert metadata.timeline_start == metadata.source_block_id * 4
            assert metadata.timeline_end == metadata.timeline_start + 3
            assert metadata.manifest_step == 1
            np.testing.assert_allclose(
                demand_starts[row],
                np.float32(0.32 + metadata.timeline_start / 1000.0),
            )

        snapshot = iterator.snapshot()
        assert snapshot.cursor == 2
        assert snapshot.repeat_count == 1
    finally:
        iterator.close()
        provider.close()


def test_episode_metadata_uses_real_timeline_values_and_manifest_step(
    tmp_path: Path,
) -> None:
    agent_configs, profile_assignments = _make_config(tmp_path)
    for group_name in GROUP_SCHEMAS:
        path = tmp_path / f"{group_name}.csv"
        frame = pd.read_csv(path)
        frame["time_idx"] = 100 + frame["time_idx"] * 15
        frame.to_csv(path, index=False)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["time_axis"]["step"] = 15
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    provider = _build_provider((agent_configs, profile_assignments))
    try:
        for split_index, block_id in enumerate(
            provider.get_split_episode_ids("train")
        ):
            metadata = provider.get_episode_metadata(
                split_index, split="train"
            )
            assert metadata.source_block_id == block_id
            assert metadata.timeline_start == 100 + block_id * 4 * 15
            assert metadata.timeline_end == metadata.timeline_start + 3 * 15
            assert metadata.manifest_step == 15
    finally:
        provider.close()


def test_snapshot_restore_replays_exact_next_batch_after_warmup(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config, num_parallel_envs=5)
    iterator = provider.batches(
        split="train",
        batch_size=5,
        seed=31,
        shuffle=True,
        repeat=True,
    )
    try:
        _ = next(iterator)
        snapshot = iterator.snapshot()
        assert json.loads(json.dumps(asdict(snapshot)))["cursor"] == 2
        expected = next(iterator)
        iterator.close()

        restored = provider.restore_batches(snapshot)
        actual = next(restored)
        _assert_same_tree_and_values(expected.profiles, actual.profiles)
        assert actual.metadata == expected.metadata
        assert restored.snapshot() == _snapshot_after_batch(
            snapshot,
            split_size=provider.get_split_episode_count("train"),
        )
    finally:
        provider.close()


def _snapshot_after_batch(
    snapshot: EpisodeScheduleSnapshot,
    *,
    split_size: int,
) -> EpisodeScheduleSnapshot:
    """Return the expected schedule state after one full-size repeated batch."""
    next_cursor = snapshot.cursor + snapshot.batch_size
    return replace(
        snapshot,
        cursor=next_cursor % split_size,
        repeat_count=snapshot.repeat_count + next_cursor // split_size,
    )


def test_default_iterator_snapshot_replays_the_warmup_batch(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config, num_parallel_envs=5)
    try:
        iter(provider)
        snapshot = provider.snapshot()
        warmup_batch = next(provider)
        provider.restore(snapshot)
        replayed_batch = next(provider)
        _assert_same_tree_and_values(warmup_batch, replayed_batch)
    finally:
        provider.close()


def test_finite_scenario_iterator_preserves_partial_batch_and_exhaustion(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config)
    iterator = provider.batches(
        split="train",
        batch_size=2,
        seed=0,
        shuffle=False,
        repeat=False,
    )
    try:
        first = next(iterator)
        second = next(iterator)
        assert first.profiles["agent"]["import_price"].shape == (2, 2, 4)
        assert second.profiles["agent"]["import_price"].shape == (1, 2, 4)
        assert len(first.metadata) == 2
        assert len(second.metadata) == 1
        with pytest.raises(StopIteration):
            next(iterator)

        exhausted = iterator.snapshot()
        assert exhausted.cursor == 3
        assert exhausted.repeat_count == 0
        iterator.close()
        restored = provider.restore_batches(exhausted)
        with pytest.raises(StopIteration):
            next(restored)
    finally:
        provider.close()


def test_exhausted_batch_readers_are_released_while_provider_stays_open(
    mixed_config: ProviderConfig,
) -> None:
    with _build_provider(mixed_config, data_storage="disk") as provider:
        reader_references = []
        for _ in range(3):
            iterator = provider.batches(
                split="train", batch_size=2, seed=0, shuffle=False, repeat=False,
            )
            reader_references.append(weakref.ref(iterator))
            batches = list(iterator)
            snapshot = iterator.snapshot()
            assert snapshot.cursor == provider.get_split_episode_count("train")
            assert len(batches[-1].metadata) == 1
            del iterator

            restored = provider.restore_batches(snapshot)
            reader_references.append(weakref.ref(restored))
            assert list(restored) == []
            assert restored.snapshot() == snapshot
            del restored

        gc.collect()
        assert all(reference() is None for reference in reader_references)
        # Exhaustion releases readers, not the provider's shared profile arrays.
        assert provider.get_episode_profiles(0, "train")["agent"][
            "import_price"
        ].shape == (2, 4)


@pytest.mark.parametrize(
    "snapshot_mutation",
    (
        {"order": (0, 0, 1)},
        {"cursor": 3},
        {"repeat_count": -1},
        {"shuffle": 1},
    ),
)
def test_restore_rejects_invalid_schedule_state(
    mixed_config: ProviderConfig,
    snapshot_mutation: dict[str, object],
) -> None:
    provider = _build_provider(mixed_config)
    iterator = provider.batches(
        split="train",
        batch_size=2,
        seed=7,
        shuffle=False,
        repeat=True,
    )
    snapshot = replace(iterator.snapshot(), **snapshot_mutation)
    iterator.close()
    try:
        with pytest.raises((TypeError, ValueError)):
            provider.restore_batches(snapshot)
    finally:
        provider.close()


def test_provider_batches_before_starting_grain_iteration(
    mixed_config: ProviderConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_slow_transform(*args, **kwargs):
        del args, kwargs
        raise AssertionError("Provider used a per-record Grain transform.")

    monkeypatch.setattr(
        providers_module.grain.IterDataset,
        "batch",
        fail_slow_transform,
    )
    monkeypatch.setattr(
        providers_module.grain.MapDataset,
        "shuffle",
        fail_slow_transform,
    )

    provider = _build_provider(mixed_config, num_parallel_envs=5)
    try:
        batch = next(iter(provider))
        assert batch["agent"]["import_price"].shape == (5, 2, 4)
        assert batch["demand"]["demand"].shape == (5, 2, 4)
    finally:
        provider.close()


def test_get_episode_returns_split_relative_compact_tree(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config)
    try:
        block_id = int(provider._split_epoch_blocks["train"][0])
        start = block_id * provider.episode_length
        end = start + provider.episode_length

        episode = provider.get_episode_profiles(0, split="train")

        for group_name, group_signals in provider._signal_data.items():
            for signal_name, source_values in group_signals.items():
                values = episode[group_name][signal_name]
                assert values.dtype == np.float32
                assert values.flags.c_contiguous
                np.testing.assert_array_equal(
                    values,
                    source_values[:, start:end],
                )
    finally:
        provider.close()


def test_split_episode_ids_are_immutable_global_block_ids(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config)
    try:
        episode_ids = provider.get_split_episode_ids("train")

        assert isinstance(episode_ids, tuple)
        assert episode_ids == tuple(
            int(block_id) for block_id in provider._split_epoch_blocks["train"]
        )
    finally:
        provider.close()


def test_normalization_stats_use_agent_and_global_device_shapes(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config)
    try:
        stats = provider.get_normalization_stats("train")

        expected = {
            "import_price_min": [100.0, 200.0],
            "import_price_max": [111.0, 211.0],
            "export_price_min": [110.0, 210.0],
            "export_price_max": [121.0, 221.0],
            "net_demand_min": [1.04, 1.94],
            "net_demand_max": [1.051, 1.973],
            "outdoor_temp_min": [10.0, 10.0],
            "outdoor_temp_max": [21.0, 21.0],
        }
        assert set(stats) == set(expected)
        for name, expected_values in expected.items():
            expected_shape = (2,)
            assert stats[name].dtype == np.float32
            assert stats[name].shape == expected_shape
            np.testing.assert_allclose(
                np.asarray(stats[name]),
                np.asarray(expected_values, dtype=np.float32),
            )
    finally:
        provider.close()


def test_memory_and_disk_storage_have_identical_trees_and_values(
    mixed_config: ProviderConfig,
) -> None:
    memory = _build_provider(mixed_config, data_storage="memory")
    disk = _build_provider(mixed_config, data_storage="disk")
    cache_path = disk.profile_cache_path

    try:
        assert memory.profile_cache_hit is False
        assert disk.profile_cache_hit is True
        assert memory.profile_cache_path == cache_path
        assert cache_path.is_dir()
        assert all(
            not isinstance(values, np.memmap)
            for group_signals in memory._signal_data.values()
            for values in group_signals.values()
        )
        assert all(
            isinstance(values, np.memmap)
            for group_signals in disk._signal_data.values()
            for values in group_signals.values()
        )
        _assert_same_tree_and_values(memory._signal_data, disk._signal_data)
        _assert_same_tree_and_values(
            memory.get_episode_profiles(0, split="train"),
            disk.get_episode_profiles(0, split="train"),
        )
        _assert_same_tree_and_values(
            next(iter(memory)),
            next(iter(disk)),
        )
    finally:
        memory.close()
        disk.close()

    assert cache_path.is_dir()
    disk.close()


@pytest.mark.parametrize("data_storage", ["memory", "disk"])
def test_public_episodes_own_arrays_that_survive_provider_close(
    mixed_config: ProviderConfig, data_storage: str,
) -> None:
    _, assignments = mixed_config
    assignments["assignment"]["agents"] = "shared"
    _write_profile_csv(
        Path(assignments["path"]) / "agent.csv",
        id_column="agent_id", schema=GROUP_SCHEMAS["agent"],
        source_values={"tariff": 200.0}, num_steps=12,
    )
    with _build_provider(mixed_config, data_storage=data_storage) as provider:
        episode = provider.get_episode(split="train", index=0)
        profiles = provider.get_episode_profiles(0, split="train")
        original_tariff = episode.profiles["agent"]["import_price"].copy()
        # A one-source episode is contiguous, so ascontiguousarray alone aliases it.
        episode.profiles["agent"]["import_price"] += 1.0
        profiles["agent"]["import_price"] += 2.0
        np.testing.assert_array_equal(
            provider.get_episode_profiles(0, split="train")["agent"]["import_price"],
            original_tariff,
        )
    np.testing.assert_array_equal(
        episode.profiles["agent"]["import_price"], original_tariff + 1.0,
    )
    np.testing.assert_array_equal(
        profiles["agent"]["import_price"], original_tariff + 2.0,
    )


def test_jax_batches_survive_disk_provider_close(
    verified_profile_data: Path, tmp_path: Path,
) -> None:
    # Isolate the actual crash: a dangling CPU buffer would kill pytest itself.
    probe = subprocess.run(
        [sys.executable, "-c", """
import sys
import jax
import numpy as np
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs.device_catalog import build_profile_requirements

agents = [dict(agent_name='home', devices=[dict(type='battery', device_name='battery')])]
for storage in ('memory', 'disk'):
    with GrainEpisodeProvider(
        agent_configs=agents,
        profile_requirements=build_profile_requirements(agents),
        profile_assignments=dict(
            path=sys.argv[1], assignment_seed=42,
            assignment=dict(agents='shared', devices={}, network={}),
        ),
        episode_length=96, num_parallel_envs=1, data_storage=storage,
    ) as provider:
        training_batch = next(iter(provider))
        reader = provider.batches(
            split='test', batch_size=1, seed=0, shuffle=False, repeat=False,
        )
        evaluation_batch = next(reader).profiles
        batches = (training_batch, evaluation_batch)
        expected = jax.tree.map(lambda leaf: np.array(leaf, copy=True), batches)
    for batch, reference in zip(jax.tree.leaves(batches), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(np.asarray(batch), reference)
print('Batches remain readable after provider close.')
""", str(verified_profile_data)],
        env={
            **os.environ, "JAX_PLATFORMS": "cpu",
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
        },
        capture_output=True, text=True, timeout=60,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr


def test_disk_provider_close_waits_for_inflight_prefetch(
    mixed_config: ProviderConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_started = Event()
    release_read = Event()
    close_started = Event()
    close_finished = Event()
    read_episode = providers_module.GrainEpisodeDataSource.__getitem__

    def delayed_second_read(source, index):
        episode = read_episode(source, index)
        if index != 1:
            return episode
        # Own the arrays before pausing so a broken close reports a test failure,
        # not a process crash from reading an already-unmapped source file.
        owned_episode = {
            group_name: {
                signal_name: values.copy()
                for signal_name, values in group_signals.items()
            }
            for group_name, group_signals in episode.items()
        }
        read_started.set()
        if not release_read.wait(timeout=5):
            raise TimeoutError("The in-flight profile read was not released.")
        return owned_episode

    monkeypatch.setattr(
        providers_module.GrainEpisodeDataSource,
        "__getitem__",
        delayed_second_read,
    )
    provider = _build_provider(
        mixed_config, data_storage="disk", num_parallel_envs=1,
    )

    def close_provider():
        close_started.set()
        provider.close()
        close_finished.set()

    closer = Thread(target=close_provider)
    try:
        next(iter(provider))
        assert read_started.wait(timeout=5)
        closer.start()
        assert close_started.wait(timeout=5)
        closed_before_read_finished = close_finished.wait(timeout=0.2)
    finally:
        release_read.set()
        if closer.ident is not None:
            closer.join(timeout=5)
        provider.close()
    assert not closer.is_alive()
    assert close_finished.is_set()
    assert not closed_before_read_finished


def test_profile_cache_is_created_outside_the_dataset(
    mixed_config: ProviderConfig,
    isolated_profile_user_cache: Path,
) -> None:
    _, profile_assignments = mixed_config
    dataset_root = Path(profile_assignments["path"]).resolve()
    provider = _build_provider(mixed_config, data_storage="disk")

    try:
        cache_path = provider.profile_cache_path.resolve()
        assert cache_path.parent == (
            isolated_profile_user_cache
            / "profiles"
            / profile_cache_module.PROFILE_CACHE_FORMAT_VERSION
        ).resolve()
        assert dataset_root not in cache_path.parents
        assert not (dataset_root / ".sageflex-cache").exists()
    finally:
        provider.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory modes are required.")
def test_provider_loads_from_a_read_only_dataset(
    mixed_config: ProviderConfig,
) -> None:
    _, profile_assignments = mixed_config
    dataset_root = Path(profile_assignments["path"])
    original_mode = stat.S_IMODE(dataset_root.stat().st_mode)
    provider = None
    dataset_root.chmod(0o555)
    try:
        provider = _build_provider(mixed_config, data_storage="disk")
        assert provider.profile_cache_path.is_dir()
        assert dataset_root not in provider.profile_cache_path.resolve().parents
    finally:
        if provider is not None:
            provider.close()
        dataset_root.chmod(original_mode)


def test_profile_cache_hit_does_not_read_csv_rows(
    mixed_config: ProviderConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _build_provider(mixed_config, data_storage="memory")
    cache_path = first.profile_cache_path
    first.close()
    validate_calls = 0
    validate_maxima = profile_cache_module.validate_scaled_profile_maxima

    def count_maxima_validation(*args, **kwargs):
        nonlocal validate_calls
        validate_calls += 1
        return validate_maxima(*args, **kwargs)

    def fail_csv_load(**_: object) -> None:
        raise AssertionError("A cache hit must not parse profile CSV rows.")

    monkeypatch.setattr(profile_source_module, "_load_profile_csv", fail_csv_load)
    monkeypatch.setattr(
        profile_cache_module,
        "validate_scaled_profile_maxima",
        count_maxima_validation,
    )
    second = _build_provider(mixed_config, data_storage="disk")
    try:
        assert second.profile_cache_hit is True
        assert second.profile_cache_path == cache_path
        assert validate_calls == 1
    finally:
        second.close()


def test_profile_cache_invalidates_when_source_csv_changes(
    mixed_config: ProviderConfig,
) -> None:
    agent_configs, profile_assignments = mixed_config
    first = _build_provider(mixed_config, data_storage="memory")
    first_cache_path = first.profile_cache_path
    first_value = float(first._signal_data["demand"]["demand"][0, 0])
    first.close()

    demand_path = Path(profile_assignments["path"]) / "demand.csv"
    frame = pd.read_csv(demand_path)
    first_source_row = (frame["device_id"] == "demand_a") & (
        frame["time_idx"] == 0
    )
    frame.loc[first_source_row, "demand__unitless"] = first_value + 0.123456
    frame.to_csv(demand_path, index=False)

    second = _build_provider(
        (agent_configs, profile_assignments),
        data_storage="memory",
    )
    try:
        assert second.profile_cache_hit is False
        assert second.profile_cache_path != first_cache_path
        assert second.profile_cache_path.is_dir()
        assert float(second._signal_data["demand"]["demand"][0, 0]) != first_value
    finally:
        second.close()


def test_dataset_identity_is_portable_while_cache_key_is_local(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    copied_root = tmp_path / "copied"
    source_root.mkdir()
    source_config = _make_config(source_root)
    copied_config = _copy_dataset(source_root, copied_root)

    source = _build_provider(source_config)
    copied = _build_provider(copied_config)
    (source_root / "demand.csv").touch()
    retouched = _build_provider(source_config)
    try:
        assert source.dataset_identity == copied.dataset_identity
        assert source.dataset_identity == retouched.dataset_identity
        assert source.dataset_identity == DatasetIdentity(
            dataset_id="provider-test-data",
            content_sha256=source.dataset_identity.content_sha256,
            portable=True,
        )
        assert len(source.dataset_identity.content_sha256) == 64
        assert source.cache_key != copied.cache_key
        assert source.cache_key != retouched.cache_key
        assert source.profile_cache_path.name == source.cache_key
        assert copied.profile_cache_path.name == copied.cache_key
    finally:
        source.close()
        copied.close()
        retouched.close()


@pytest.mark.parametrize(
    "changed_file",
    (
        "manifest.json",
        "data-plan.json",
        "agent.csv",
        "demand.csv",
        "solar.csv",
        "heat_pump.csv",
    ),
)
def test_dataset_content_hash_covers_manifest_and_every_required_csv(
    tmp_path: Path,
    changed_file: str,
) -> None:
    source_root = tmp_path / "source"
    changed_root = tmp_path / "changed"
    source_root.mkdir()
    source_config = _make_config(source_root)
    changed_config = _copy_dataset(source_root, changed_root)
    changed_path = changed_root / changed_file
    changed_path.write_bytes(changed_path.read_bytes() + b"\n")

    source = _build_provider(source_config)
    changed = _build_provider(changed_config)
    try:
        assert (
            source.dataset_identity.content_sha256
            != changed.dataset_identity.content_sha256
        )
    finally:
        source.close()
        changed.close()


def test_cache_hit_reuses_stored_portable_identity_without_hashing_sources(
    mixed_config: ProviderConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _build_provider(mixed_config)
    expected_identity = first.dataset_identity
    first.close()

    def fail_source_hash(**_: object) -> None:
        raise AssertionError("A local cache hit must not hash source CSV bytes.")

    monkeypatch.setattr(
        profile_cache_module,
        "build_portable_dataset_identity",
        fail_source_hash,
    )
    second = _build_provider(mixed_config)
    try:
        assert second.profile_cache_hit is True
        assert second.dataset_identity == expected_identity
    finally:
        second.close()


def test_cache_rejects_invalid_portable_identity_metadata(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config)
    cache_manifest = provider.profile_cache_path / "cache.json"
    provider.close()
    metadata = json.loads(cache_manifest.read_text(encoding="utf-8"))
    metadata["dataset_identity"]["content_sha256"] = "NOT-A-DIGEST"
    cache_manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        _build_provider(mixed_config)


def test_profile_cache_identity_includes_target_scales(
    mixed_config: ProviderConfig,
) -> None:
    original_configs, profile_assignments = mixed_config
    safe_configs = copy.deepcopy(original_configs)
    safe_configs[0]["devices"].append(
        {
            "type": "demand",
            "device_name": "demand_secondary",
            "peak_power_kW": 1.0,
        }
    )
    profile_assignments["assignment"]["devices"]["demand"] = "shared"
    demand_path = Path(profile_assignments["path"]) / "demand.csv"
    demand_frame = pd.read_csv(demand_path)
    demand_frame["demand__unitless"] = 1.0
    demand_frame.to_csv(demand_path, index=False)

    safe = GrainEpisodeProvider(
        agent_configs=safe_configs,
        profile_requirements=build_profile_requirements(safe_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=0.0,
        data_storage="memory",
    )
    safe_cache_path = safe.profile_cache_path
    safe.close()

    scaled_configs = copy.deepcopy(safe_configs)
    for device in scaled_configs[0]["devices"]:
        if device["type"] == "demand":
            device["peak_power_kW"] = 2.0
    scaled = GrainEpisodeProvider(
        agent_configs=scaled_configs,
        profile_requirements=build_profile_requirements(scaled_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=0.0,
        data_storage="memory",
    )
    scaled_cache_path = scaled.profile_cache_path
    try:
        assert scaled.profile_cache_hit is False
        assert scaled_cache_path != safe_cache_path
    finally:
        scaled.close()

    unsafe_configs = copy.deepcopy(scaled_configs)
    for device in unsafe_configs[0]["devices"]:
        if device["type"] == "demand":
            device["peak_power_kW"] = 2.0e38

    with pytest.raises(ValueError, match="agent=.*time_idx"):
        GrainEpisodeProvider(
            agent_configs=unsafe_configs,
            profile_requirements=build_profile_requirements(unsafe_configs),
            profile_assignments=profile_assignments,
            episode_length=4,
            num_parallel_envs=1,
            test_fraction=0.0,
            data_storage="memory",
        )

    assert safe_cache_path.is_dir()


def test_corrupt_profile_cache_fails_without_csv_fallback(
    mixed_config: ProviderConfig,
) -> None:
    first = _build_provider(mixed_config, data_storage="memory")
    cache_manifest = first.profile_cache_path / "cache.json"
    first.close()
    cache_manifest.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        _build_provider(mixed_config, data_storage="memory")


def test_cache_publish_accepts_an_identical_concurrent_winner(
    mixed_config: ProviderConfig,
) -> None:
    provider = _build_provider(mixed_config, data_storage="memory")
    _, profile_assignments = mixed_config
    cache_path = profile_cache_module.resolve_profile_cache_directory() / "concurrent-cache"
    profile_data = profile_source_module.LoadedProfileData(
        timeline=provider.timeline,
        signals=provider._signal_data,
        profile_plan=provider.profile_plan,
        assignments=provider.data_assignments,
        num_devices=provider.num_devices,
    )
    try:
        profile_cache_module._write_profile_cache(
            cache_path=cache_path,
            profile_data=profile_data,
            cache_key="concurrent-test",
            dataset_identity=provider.dataset_identity,
        )
        profile_cache_module._write_profile_cache(
            cache_path=cache_path,
            profile_data=profile_data,
            cache_key="concurrent-test",
            dataset_identity=provider.dataset_identity,
        )
        assert (cache_path / "cache.json").is_file()
    finally:
        provider.close()


def test_auto_storage_uses_exact_compact_byte_formula(
    mixed_config: ProviderConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_steps = 12
    # Two tariff signals with P=2, demand P=2, shared solar P=1,
    # and shared heat-pump temperature P=1: eight float32 values per timestep.
    compact_values_per_step = 2 * 2 + 2 + 1 + 1
    expected_bytes = (
        num_steps
        * compact_values_per_step
        * np.dtype(np.float32).itemsize
    )

    monkeypatch.setattr(
        providers_module,
        "AUTO_MEMORY_LIMIT_BYTES",
        expected_bytes,
    )
    memory = _build_provider(mixed_config, data_storage="auto")
    try:
        assert memory.compact_bytes == expected_bytes
        expected_batch_bytes = (
            memory.num_parallel_envs
            * memory.episode_length
            * compact_values_per_step
            * np.dtype(np.float32).itemsize
        )
        assert memory.episode_batch_bytes == expected_batch_bytes
        assert memory.data_storage == "memory"
    finally:
        memory.close()

    monkeypatch.setattr(
        providers_module,
        "AUTO_MEMORY_LIMIT_BYTES",
        expected_bytes - 1,
    )
    disk = _build_provider(mixed_config, data_storage="auto")
    try:
        assert disk.compact_bytes == expected_bytes
        assert disk.episode_batch_bytes == expected_batch_bytes
        assert disk.data_storage == "disk"
    finally:
        disk.close()


def test_fixed_length_blocks_are_non_overlapping() -> None:
    blocks = BaseEpisodeProvider.build_fixed_length_episode_blocks(
        [(2, 10), (15, 20)],
        episode_length=3,
    )

    assert blocks == [(2, 5), (5, 8), (15, 18)]


def test_split_block_counts_are_exact() -> None:
    splits = BaseEpisodeProvider.build_split_epoch_blocks(
        num_episode_blocks=10,
        test_fraction=0.2,
        validation_fraction=0.1,
    )

    np.testing.assert_array_equal(
        splits["train"], np.arange(7, dtype=np.int32)
    )
    np.testing.assert_array_equal(
        splits["validation"], np.arange(7, 8, dtype=np.int32)
    )
    np.testing.assert_array_equal(
        splits["test"], np.arange(8, 10, dtype=np.int32)
    )
    split_names = tuple(splits)
    for left_index, left_name in enumerate(split_names):
        for right_name in split_names[left_index + 1 :]:
            assert set(splits[left_name]).isdisjoint(splits[right_name])

    # Episode ID n owns the half-open raw window [n * T, (n + 1) * T).
    episode_length = 4
    raw_windows = {
        split_name: {
            (int(block_id) * episode_length, (int(block_id) + 1) * episode_length)
            for block_id in block_ids
        }
        for split_name, block_ids in splits.items()
    }
    for left_index, left_name in enumerate(split_names):
        for right_name in split_names[left_index + 1 :]:
            assert raw_windows[left_name].isdisjoint(raw_windows[right_name])


def test_default_heldout_iteration_preserves_chronological_order(
    tmp_path: Path,
) -> None:
    agent_configs, profile_assignments = _make_config(tmp_path, num_steps=24)
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=1 / 3,
        validation_fraction=1 / 3,
        seed=19,
        data_storage="memory",
    )
    try:
        for split in ("validation", "test"):
            provider.set_split(split)
            iter(provider)
            snapshot = provider.snapshot()
            assert snapshot.order == provider.get_split_episode_ids(split)
            assert snapshot.shuffle is False
            assert snapshot.repeat is False
            with pytest.raises(ValueError, match="shuffle=False"):
                provider.batches(
                    split=split,
                    batch_size=1,
                    seed=0,
                    shuffle=True,
                    repeat=False,
                )
            with pytest.raises(ValueError, match="repeat=False"):
                provider.batches(
                    split=split,
                    batch_size=1,
                    seed=0,
                    shuffle=False,
                    repeat=True,
                )
            with pytest.raises(ValueError, match="canonical chronological"):
                provider.restore_batches(
                    replace(snapshot, order=tuple(reversed(snapshot.order)))
                )
    finally:
        provider.close()


def test_training_normalization_uses_only_training_episode_ids(
    mixed_config: ProviderConfig,
) -> None:
    agent_configs, profile_assignments = mixed_config
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=1 / 3,
        validation_fraction=0.0,
        seed=19,
        data_storage="memory",
    )
    try:
        train_ids = provider.get_split_episode_ids("train")
        test_ids = provider.get_split_episode_ids("test")
        assert set(train_ids).isdisjoint(test_ids)

        source_rows = provider.profile_plan.group("agent").source_rows
        import_profiles = provider._signal_data["agent"]["import_price"]
        # Selected training data is float32 (A, N_train * T).
        selected_training_values = np.concatenate(
            [
                import_profiles[
                    source_rows,
                    episode_id * provider.episode_length : (
                        episode_id + 1
                    )
                    * provider.episode_length,
                ]
                for episode_id in train_ids
            ],
            axis=1,
        )
        stats = provider.get_normalization_stats("train")

        np.testing.assert_array_equal(
            stats["import_price_min"],
            selected_training_values.min(axis=1),
        )
        np.testing.assert_array_equal(
            stats["import_price_max"],
            selected_training_values.max(axis=1),
        )
    finally:
        provider.close()


def test_passive_aggregation_checks_overflow_in_heldout_blocks(
    tmp_path: Path,
) -> None:
    episode_length = 4
    num_blocks = 3
    seed = 29
    split_ids = BaseEpisodeProvider.build_split_epoch_blocks(
        num_episode_blocks=num_blocks,
        test_fraction=1 / 3,
        validation_fraction=0.0,
    )
    heldout_block = int(split_ids["test"][0])
    num_steps = episode_length * num_blocks
    demand = np.full((num_steps,), 0.1, dtype=np.float32)
    demand[
        heldout_block * episode_length : (heldout_block + 1) * episode_length
    ] = 1.0
    pd.DataFrame(
        {
            "time_idx": np.arange(num_steps, dtype=np.int32),
            "agent_id": ["tariff"] * num_steps,
            "import_price__GBP_per_kWh": np.full(
                (num_steps,), 0.2, dtype=np.float32
            ),
            "export_price__GBP_per_kWh": np.full(
                (num_steps,), 0.1, dtype=np.float32
            ),
        }
    ).to_csv(tmp_path / "agent.csv", index=False)
    pd.DataFrame(
        {
            "time_idx": np.arange(num_steps, dtype=np.int32),
            "device_id": ["shared_demand"] * num_steps,
            "demand__unitless": demand,
        }
    ).to_csv(tmp_path / "demand.csv", index=False)
    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": "heldout-passive-overflow",
        "time_axis": {
            "column": "time_idx",
            "step": 1,
            "interval_seconds": 900,
        },
        "groups": {
            "agent": {
                "file": "agent.csv",
                "id_column": "agent_id",
                "signals": GROUP_SCHEMAS["agent"],
            },
            "demand": {
                "file": "demand.csv",
                "id_column": "device_id",
                "signals": GROUP_SCHEMAS["demand"],
            },
        },
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (tmp_path / "data-plan.json").write_text(
        json.dumps({"schema_version": "provider-test-fixture"}),
        encoding="utf-8",
    )
    agent_configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "demand",
                    "device_name": "demand_a",
                    "peak_power_kW": 2.0e38,
                },
                {
                    "type": "demand",
                    "device_name": "demand_b",
                    "peak_power_kW": 2.0e38,
                },
            ],
        }
    ]

    with pytest.raises(ValueError, match="agent=.*time_idx"):
        GrainEpisodeProvider(
            agent_configs=agent_configs,
            profile_requirements=build_profile_requirements(agent_configs),
            profile_assignments={
                "path": tmp_path,
                "assignment": {
                    "agents": "shared",
                    "devices": {"demand": "shared"},
                    "network": {},
                },
                "assignment_seed": 7,
            },
            episode_length=episode_length,
            num_parallel_envs=1,
            test_fraction=1 / 3,
            seed=seed,
        )


def test_training_provider_allows_validation_but_rejects_test(
    mixed_config: ProviderConfig,
) -> None:
    agent_configs, profile_assignments = mixed_config
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=1 / 3,
        validation_fraction=1 / 3,
        seed=23,
        data_storage="memory",
        allowed_splits=("train", "validation"),
    )
    try:
        assert provider.get_split_episode_count("validation") == 1
        assert set(provider.splits) == {"train", "validation"}
        assert not hasattr(provider, "signal_data")
        validation_episode = provider.get_episode_profiles(
            0, split="validation"
        )
        assert validation_episode["agent"]["import_price"].dtype == np.float32

        with pytest.raises(DatasetSplitAccessError, match="runtime purpose"):
            provider.get_split_episode_ids("test")
        with pytest.raises(
            DatasetSplitAccessError,
            match="training split only",
        ):
            provider.get_normalization_stats("validation")
    finally:
        provider.close()


def test_saved_split_ids_restore_consistent_membership(
    mixed_config: ProviderConfig,
) -> None:
    agent_configs, profile_assignments = mixed_config
    saved_splits = {
        "train": [0],
        "validation": [1],
        "test": [2],
    }
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=1 / 3,
        validation_fraction=1 / 3,
        seed=23,
        data_storage="memory",
        saved_split_episode_ids=saved_splits,
    )
    try:
        assert provider.splits == {
            name: tuple(block_ids)
            for name, block_ids in saved_splits.items()
        }
    finally:
        provider.close()


def test_saved_split_ids_reject_nonchronological_membership(
    mixed_config: ProviderConfig,
) -> None:
    agent_configs, profile_assignments = mixed_config
    with pytest.raises(ValueError, match="chronological"):
        GrainEpisodeProvider(
            agent_configs=agent_configs,
            profile_requirements=build_profile_requirements(agent_configs),
            profile_assignments=profile_assignments,
            episode_length=4,
            num_parallel_envs=1,
            test_fraction=1 / 3,
            validation_fraction=1 / 3,
            seed=23,
            data_storage="memory",
            saved_split_episode_ids={
                "train": [2],
                "validation": [0],
                "test": [1],
            },
        )


@pytest.mark.parametrize(
    "saved_splits",
    [
        {"train": [0], "validation": [1], "test": [1]},
        {"train": [0], "validation": [], "test": [1, 2]},
        {"train": [0], "validation": [1], "test": [3]},
    ],
)
def test_saved_split_ids_reject_overlap_count_or_range_errors(
    mixed_config: ProviderConfig,
    saved_splits: dict[str, list[int]],
) -> None:
    agent_configs, profile_assignments = mixed_config
    with pytest.raises(ValueError, match="episodes|exactly once"):
        GrainEpisodeProvider(
            agent_configs=agent_configs,
            profile_requirements=build_profile_requirements(agent_configs),
            profile_assignments=profile_assignments,
            episode_length=4,
            num_parallel_envs=1,
            test_fraction=1 / 3,
            validation_fraction=1 / 3,
            seed=23,
            data_storage="memory",
            saved_split_episode_ids=saved_splits,
        )


@pytest.mark.parametrize(
    ("test_fraction", "validation_fraction", "message"),
    [
        (0.1, 0.0, "no test episodes"),
        (0.0, 0.1, "no validation episodes"),
    ],
)
def test_nonzero_split_proportions_must_produce_an_episode(
    mixed_config: ProviderConfig,
    test_fraction: float,
    validation_fraction: float,
    message: str,
) -> None:
    agent_configs, profile_assignments = mixed_config
    with pytest.raises(ValueError, match=message):
        GrainEpisodeProvider(
            agent_configs=agent_configs,
            profile_requirements=build_profile_requirements(agent_configs),
            profile_assignments=profile_assignments,
            episode_length=4,
            num_parallel_envs=1,
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
            seed=12,
        )


@pytest.mark.parametrize(
    ("test_fraction", "validation_fraction"),
    [(-0.1, 0.0), (0.0, -0.1), (0.8, 0.2)],
)
def test_invalid_split_proportions_fail(
    test_fraction: float,
    validation_fraction: float,
) -> None:
    with pytest.raises(ValueError):
        BaseEpisodeProvider.build_split_epoch_blocks(
            num_episode_blocks=4,
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
        )


@pytest.mark.parametrize(
    ("test_fraction", "validation_fraction", "error_type"),
    (
        (True, 0.0, TypeError),
        ("0.2", 0.0, TypeError),
        (float("nan"), 0.0, ValueError),
        (0.0, float("inf"), ValueError),
    ),
)
def test_split_proportions_reject_coercion_and_nonfinite_values(
    test_fraction: object,
    validation_fraction: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        BaseEpisodeProvider.build_split_epoch_blocks(
            num_episode_blocks=4,
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
        )


@pytest.mark.parametrize("split", (" train", "TRAIN", 1, None))
def test_split_names_are_exact(split: object) -> None:
    provider = BaseEpisodeProvider()

    with pytest.raises(ValueError, match="Unsupported split"):
        provider._validate_split(split)


def test_allowed_splits_must_include_training_data() -> None:
    with pytest.raises(ValueError, match="containing 'train'"):
        BaseEpisodeProvider(allowed_splits=("test",))


def test_begin_epoch_revalidates_runtime_split_permissions(
    mixed_config: ProviderConfig,
) -> None:
    agent_configs, profile_assignments = mixed_config
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=0.0,
        allowed_splits=("train", "validation"),
    )
    try:
        provider.split = "test"
        with pytest.raises(DatasetSplitAccessError, match="runtime purpose"):
            provider.begin_epoch()
    finally:
        provider.close()


@pytest.mark.parametrize("split", ("", 0))
def test_normalization_split_does_not_use_truthiness_fallback(
    mixed_config: ProviderConfig,
    split: object,
) -> None:
    provider = _build_provider(mixed_config)
    try:
        with pytest.raises(ValueError, match="Unsupported split"):
            provider.get_normalization_stats(split)
    finally:
        provider.close()


@pytest.mark.parametrize(
    ("split_index", "error_type"),
    ((True, TypeError), (1.0, TypeError), ("0", TypeError), (-1, ValueError)),
)
def test_episode_index_is_a_genuine_non_negative_integer(
    mixed_config: ProviderConfig,
    split_index: object,
    error_type: type[Exception],
) -> None:
    provider = _build_provider(mixed_config)
    try:
        with pytest.raises(error_type, match="split_index"):
            provider.get_episode_profiles(split_index, split="train")
    finally:
        provider.close()


def test_provider_requires_dataset_length_divisible_by_episode_length(
    tmp_path: Path,
) -> None:
    agent_configs, profile_assignments = _make_config(
        tmp_path,
        num_steps=5,
    )

    with pytest.raises(ValueError, match="must be divisible"):
        GrainEpisodeProvider(
            agent_configs=agent_configs,
            profile_requirements=build_profile_requirements(agent_configs),
            profile_assignments=profile_assignments,
            episode_length=2,
            num_parallel_envs=1,
        )


@pytest.mark.parametrize(
    ("episode_length", "num_parallel_envs", "message"),
    [
        (0, 1, "episode_length"),
        (1.0, 1, "episode_length"),
        (1, 0, "num_parallel_envs"),
        (1, 1.0, "num_parallel_envs"),
    ],
)
def test_provider_requires_positive_integer_sizes(
    episode_length: int | float,
    num_parallel_envs: int | float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        GrainEpisodeProvider(
            agent_configs=[],
            profile_requirements=(),
            profile_assignments={},
            episode_length=episode_length,
            num_parallel_envs=num_parallel_envs,
        )


def test_provider_rejects_unknown_storage_mode() -> None:
    with pytest.raises(ValueError, match="data_storage"):
        GrainEpisodeProvider(
            agent_configs=[],
            profile_requirements=(),
            profile_assignments={},
            episode_length=1,
            num_parallel_envs=1,
            data_storage="cache",
        )


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    (
        ("data_storage", " memory", ValueError),
        ("data_storage", 1, TypeError),
        ("seed", True, TypeError),
        ("seed", 1.0, TypeError),
        ("seed", -1, ValueError),
    ),
)
def test_provider_rejects_ambiguous_static_values(
    field: str,
    value: object,
    error_type: type[Exception],
) -> None:
    kwargs = {
        "agent_configs": [],
        "profile_requirements": (),
        "profile_assignments": {},
        "episode_length": 1,
        "num_parallel_envs": 1,
    }
    kwargs[field] = value

    with pytest.raises(error_type):
        GrainEpisodeProvider(**kwargs)
