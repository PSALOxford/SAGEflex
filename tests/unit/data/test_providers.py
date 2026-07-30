from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sageflex.data.providers as providers_module
from sageflex.data.device_data import DEVICE_DATA_SCHEMA
from sageflex.data.providers import BaseEpisodeProvider, GrainEpisodeProvider


_SIGNAL_OFFSETS = {
    "import_price": 0.0,
    "export_price": 10.0,
    "demand": 20.0,
    "solar": 30.0,
    "outdoor_temp": 40.0,
}


def _agents() -> list[dict]:
    """Return devices interleaved by type in global config order."""
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
                {"type": "heat_pump", "device_name": "heat_pump_main"},
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "gen", "device_name": "generator"},
                {"type": "battery", "device_name": "battery_main"},
                {"type": "heat_pump", "device_name": "heat_pump_main"},
            ],
        },
    ]


def _write_device_csv(
    path: Path,
    *,
    device_type: str,
    device_values: dict[str, float],
    num_steps: int = 12,
) -> None:
    rows: list[dict[str, float | int | str]] = []
    for device_id, base_value in device_values.items():
        for time_idx in range(num_steps):
            row: dict[str, float | int | str] = {
                "time_idx": time_idx,
                "device_id": device_id,
            }
            for signal_name, column_name in DEVICE_DATA_SCHEMA[
                device_type
            ].items():
                row[column_name] = (
                    base_value + _SIGNAL_OFFSETS[signal_name] + time_idx
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def mixed_config(tmp_path: Path) -> tuple[list[dict], dict[str, dict]]:
    battery_path = tmp_path / "battery.csv"
    heat_pump_path = tmp_path / "heat_pump.csv"
    gen_path = tmp_path / "gen.csv"
    _write_device_csv(
        battery_path,
        device_type="battery",
        device_values={"battery_z": 200.0, "battery_a": 100.0},
    )
    _write_device_csv(
        heat_pump_path,
        device_type="heat_pump",
        device_values={"hp_z": 400.0, "hp_a": 300.0},
    )
    _write_device_csv(
        gen_path,
        device_type="gen",
        device_values={"gen_a": 500.0},
    )
    device_data = {
        "battery": {"path": battery_path, "shared": False},
        "heat_pump": {"path": heat_pump_path, "shared": True},
        "gen": {"path": gen_path, "shared": False},
    }
    return _agents(), device_data


def _build_provider(
    mixed_config: tuple[list[dict], dict[str, dict]],
    *,
    data_storage: str = "memory",
    episodes_per_batch: int = 2,
) -> GrainEpisodeProvider:
    agent_configs, device_data = mixed_config
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        device_data=device_data,
        episode_length=4,
        episodes_per_batch=episodes_per_batch,
        test_prop=0.0,
        validation_prop=0.0,
        seed=7,
        data_storage=data_storage,
    )


def _assert_same_tree_and_values(left: dict, right: dict) -> None:
    assert set(left) == set(right)
    for device_type in left:
        assert set(left[device_type]) == set(right[device_type])
        for signal_name in left[device_type]:
            np.testing.assert_array_equal(
                np.asarray(left[device_type][signal_name]),
                np.asarray(right[device_type][signal_name]),
            )


@pytest.mark.parametrize("episodes_per_batch", [2, 5])
def test_compact_batches_are_nested_fixed_size_and_infinite(
    mixed_config: tuple[list[dict], dict[str, dict]],
    episodes_per_batch: int,
) -> None:
    provider = _build_provider(
        mixed_config,
        episodes_per_batch=episodes_per_batch,
    )
    try:
        iterator = iter(provider)
        for _ in range(5):
            batch = next(iterator)
            assert set(batch) == {"battery", "heat_pump", "gen"}
            assert set(batch["battery"]) == {
                "import_price",
                "export_price",
                "demand",
                "solar",
            }
            assert set(batch["heat_pump"]) == {
                "import_price",
                "export_price",
                "demand",
                "solar",
                "outdoor_temp",
            }
            assert set(batch["gen"]) == {
                "import_price",
                "export_price",
                "demand",
                "solar",
            }
            assert batch["battery"]["demand"].shape == (
                episodes_per_batch,
                2,
                4,
            )
            assert batch["heat_pump"]["demand"].shape == (
                episodes_per_batch,
                1,
                4,
            )
            assert batch["heat_pump"]["outdoor_temp"].shape == (
                episodes_per_batch,
                1,
                4,
            )
            assert batch["gen"]["demand"].shape == (
                episodes_per_batch,
                1,
                4,
            )
            for type_signals in batch.values():
                for values in type_signals.values():
                    assert values.dtype == np.float32

        # Interleaved configured-device mappings are static provider metadata.
        np.testing.assert_array_equal(
            provider.device_layouts["battery"]["device_indices"],
            np.asarray([0, 3], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            provider.device_layouts["heat_pump"]["device_indices"],
            np.asarray([1, 4], dtype=np.int32),
        )
        assert all(
            mapping_name not in type_signals
            for type_signals in batch.values()
            for mapping_name in ("device_indices", "source_indices", "source_ids")
        )
    finally:
        provider.close()


def test_batch_larger_than_split_reads_every_episode_before_repeating(
    mixed_config: tuple[list[dict], dict[str, dict]],
) -> None:
    provider = _build_provider(mixed_config, episodes_per_batch=5)
    try:
        batch = next(iter(provider))
        # The train split has three four-step episodes. Grain repeats the
        # iterator-level permutation, so a five-episode batch includes all three.
        episode_starts = np.asarray(batch["battery"]["demand"])[:, 0, 0]
        assert set(episode_starts.tolist()) == {120.0, 124.0, 128.0}
    finally:
        provider.close()


def test_iterator_repeats_one_shuffled_split_cycle(
    mixed_config: tuple[list[dict], dict[str, dict]],
) -> None:
    provider = _build_provider(mixed_config, episodes_per_batch=2)
    try:
        iterator = iter(provider)
        first_cycle = [
            np.asarray(next(iterator)["battery"]["demand"])
            for _ in range(3)
        ]
        second_cycle = [
            np.asarray(next(iterator)["battery"]["demand"])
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


def test_provider_batches_before_starting_grain_iteration(
    mixed_config: tuple[list[dict], dict[str, dict]],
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

    provider = _build_provider(mixed_config, episodes_per_batch=5)
    try:
        batch = next(iter(provider))
        assert batch["battery"]["demand"].shape == (5, 2, 4)
    finally:
        provider.close()


def test_get_episode_returns_split_relative_compact_tree(
    mixed_config: tuple[list[dict], dict[str, dict]],
) -> None:
    provider = _build_provider(mixed_config)
    try:
        block_id = int(provider._split_epoch_blocks["train"][0])
        start = block_id * provider.episode_length
        end = start + provider.episode_length

        episode = provider.get_episode(0, split="train")

        for device_type, type_signals in provider.signal_data.items():
            for signal_name, source_values in type_signals.items():
                values = episode[device_type][signal_name]
                assert values.dtype == np.float32
                assert values.flags.c_contiguous
                np.testing.assert_array_equal(
                    values,
                    source_values[:, start:end],
                )
    finally:
        provider.close()


def test_normalization_stats_expand_compact_profiles_in_global_device_order(
    mixed_config: tuple[list[dict], dict[str, dict]],
) -> None:
    provider = _build_provider(mixed_config)
    try:
        stats = provider.get_normalization_stats("train")

        expected = {
            "import_price_min": [100.0, 300.0, 500.0, 200.0, 300.0],
            "import_price_max": [111.0, 311.0, 511.0, 211.0, 311.0],
            "export_price_min": [110.0, 310.0, 510.0, 210.0, 310.0],
            "export_price_max": [121.0, 321.0, 521.0, 221.0, 321.0],
            "net_demand_min": [-10.0, -10.0, -10.0, -10.0, -10.0],
            "net_demand_max": [-10.0, -10.0, -10.0, -10.0, -10.0],
            "outdoor_temp_min": [0.0, 340.0, 0.0, 0.0, 340.0],
            "outdoor_temp_max": [0.0, 351.0, 0.0, 0.0, 351.0],
        }
        assert set(stats) == set(expected)
        for name, expected_values in expected.items():
            assert stats[name].dtype == np.float32
            assert stats[name].shape == (5,)
            np.testing.assert_allclose(
                np.asarray(stats[name]),
                np.asarray(expected_values, dtype=np.float32),
            )
    finally:
        provider.close()


def test_memory_and_disk_storage_have_identical_trees_and_values(
    mixed_config: tuple[list[dict], dict[str, dict]],
) -> None:
    memory = _build_provider(mixed_config, data_storage="memory")
    disk = _build_provider(mixed_config, data_storage="disk")
    assert disk._temporary_directory is not None
    temporary_path = Path(disk._temporary_directory.name)

    try:
        assert all(
            not isinstance(values, np.memmap)
            for type_signals in memory.signal_data.values()
            for values in type_signals.values()
        )
        assert all(
            isinstance(values, np.memmap)
            for type_signals in disk.signal_data.values()
            for values in type_signals.values()
        )
        _assert_same_tree_and_values(memory.signal_data, disk.signal_data)
        _assert_same_tree_and_values(
            memory.get_episode(0, split="train"),
            disk.get_episode(0, split="train"),
        )
        _assert_same_tree_and_values(
            next(iter(memory)),
            next(iter(disk)),
        )
    finally:
        memory.close()
        disk.close()

    assert not temporary_path.exists()
    disk.close()


def test_auto_storage_uses_exact_compact_byte_formula(
    mixed_config: tuple[list[dict], dict[str, dict]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_steps = 12
    # battery: 4 signals * P=2; shared HP: 5 * P=1; gen: 4 * P=1.
    expected_bytes = num_steps * (4 * 2 + 5 * 1 + 4 * 1) * np.dtype(
        np.float32
    ).itemsize

    monkeypatch.setattr(
        providers_module,
        "AUTO_MEMORY_LIMIT_BYTES",
        expected_bytes,
    )
    memory = _build_provider(mixed_config, data_storage="auto")
    try:
        assert memory.compact_bytes == expected_bytes
        expected_batch_bytes = (
            memory.episodes_per_batch
            * memory.episode_length
            * (4 * 2 + 5 * 1 + 4 * 1)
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
        test_prop=0.2,
        validation_prop=0.1,
        rng=np.random.default_rng(12),
    )

    assert splits["train"].shape == (7,)
    assert splits["test"].shape == (2,)
    assert splits["validation"].shape == (1,)
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(splits.values()))),
        np.arange(10, dtype=np.int32),
    )


@pytest.mark.parametrize(
    ("test_prop", "validation_prop", "message"),
    [
        (0.1, 0.0, "no test episodes"),
        (0.0, 0.1, "no validation episodes"),
    ],
)
def test_nonzero_split_proportions_must_produce_an_episode(
    mixed_config: tuple[list[dict], dict[str, dict]],
    test_prop: float,
    validation_prop: float,
    message: str,
) -> None:
    agent_configs, device_data = mixed_config
    with pytest.raises(ValueError, match=message):
        GrainEpisodeProvider(
            agent_configs=agent_configs,
            device_data=device_data,
            episode_length=4,
            episodes_per_batch=1,
            test_prop=test_prop,
            validation_prop=validation_prop,
            seed=12,
        )


@pytest.mark.parametrize(
    ("test_prop", "validation_prop"),
    [(-0.1, 0.0), (0.0, -0.1), (0.8, 0.2)],
)
def test_invalid_split_proportions_fail(
    test_prop: float,
    validation_prop: float,
) -> None:
    with pytest.raises(ValueError):
        BaseEpisodeProvider.build_split_epoch_blocks(
            num_episode_blocks=4,
            test_prop=test_prop,
            validation_prop=validation_prop,
            rng=np.random.default_rng(0),
        )


def test_provider_requires_dataset_length_divisible_by_episode_length(
    tmp_path: Path,
) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_0": 1.0},
        num_steps=5,
    )

    with pytest.raises(ValueError, match="must be divisible"):
        GrainEpisodeProvider(
            agent_configs=[
                {
                    "agent_name": "home",
                    "devices": [
                        {"type": "battery", "device_name": "battery_main"},
                    ],
                }
            ],
            device_data={"battery": {"path": path, "shared": True}},
            episode_length=2,
            episodes_per_batch=1,
        )


@pytest.mark.parametrize(
    ("episode_length", "episodes_per_batch", "message"),
    [
        (0, 1, "episode_length"),
        (1.0, 1, "episode_length"),
        (1, 0, "episodes_per_batch"),
        (1, 1.0, "episodes_per_batch"),
    ],
)
def test_provider_requires_positive_integer_sizes(
    episode_length: int | float,
    episodes_per_batch: int | float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        GrainEpisodeProvider(
            agent_configs=[],
            device_data={},
            episode_length=episode_length,
            episodes_per_batch=episodes_per_batch,
        )


def test_provider_rejects_unknown_storage_mode() -> None:
    with pytest.raises(ValueError, match="data_storage"):
        GrainEpisodeProvider(
            agent_configs=[],
            device_data={},
            episode_length=1,
            episodes_per_batch=1,
            data_storage="cache",
        )
