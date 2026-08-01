"""Compact Grain episode provider for configured agent and device CSV data."""

from __future__ import annotations

import math
from numbers import Real
import operator
from types import TracebackType
from typing import Any, TypeAlias

import chex
import grain
import jax
import jax.numpy as jnp
import numpy as np

from .grain_sources import CompactEpisode, GrainEpisodeDataSource
from .profile_data import (
    AGENT_DATA_GROUP,
    CompactProfileData,
    flatten_config_devices,
    format_data_assignments,
    load_cached_profile_data,
)
from .profile_schema import ProfileRequirement, ResolvedProfilePlan


EpisodeBatch: TypeAlias = dict[str, dict[str, chex.Array]]
AgentStructureSignature: TypeAlias = tuple[str, ...]
DeviceStructureSignature: TypeAlias = tuple[tuple[str, str, str, float], ...]

AUTO_MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
DATA_STORAGE_OPTIONS = ("auto", "memory", "disk")
SPLIT_NAMES = ("train", "validation", "test")


def _require_split_proportion(value: object, name: str) -> float:
    """Require an exact finite real split proportion in ``[0, 1)``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar, not {value!r}.")
    proportion = float(value)
    if not math.isfinite(proportion):
        raise ValueError(f"{name} must be finite.")
    if not 0.0 <= proportion < 1.0:
        raise ValueError(f"{name} must be in [0, 1).")
    return proportion


def _require_non_negative_integer(value: object, name: str) -> int:
    """Require a genuine non-negative integer."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool.")
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer, not {value!r}.") from error
    if integer < 0:
        raise ValueError(f"{name} must be non-negative.")
    return int(integer)


class BaseEpisodeProvider:
    """Base interface shared by dataset-backed episode providers."""

    agent_signature: AgentStructureSignature
    device_signature: DeviceStructureSignature
    profile_plan: ResolvedProfilePlan
    passive_net_max_abs_by_agent: chex.Array  # float32 (A,)
    tariff_max_abs_by_agent: chex.Array  # float32 (A,)

    def __init__(
        self,
        *,
        allowed_splits: tuple[str, ...] = SPLIT_NAMES,
    ) -> None:
        if (
            not isinstance(allowed_splits, tuple)
            or not allowed_splits
            or len(set(allowed_splits)) != len(allowed_splits)
            or any(split not in SPLIT_NAMES for split in allowed_splits)
            or "train" not in allowed_splits
        ):
            raise ValueError(
                "allowed_splits must be a non-empty unique subset of "
                f"{SPLIT_NAMES} containing 'train'."
            )
        self.allowed_splits = frozenset(allowed_splits)
        self.split = "train"

    def __iter__(self):
        self.begin_epoch()
        return self

    def __next__(self) -> EpisodeBatch:
        raise NotImplementedError

    @staticmethod
    def build_fixed_length_episode_blocks(
        contiguous_blocks: list[tuple[int, int]],
        episode_length: int,
    ) -> list[tuple[int, int]]:
        """Split contiguous ranges into non-overlapping fixed-length windows."""
        windows: list[tuple[int, int]] = []
        for start, end in contiguous_blocks:
            num_windows = (end - start) // episode_length
            windows.extend(
                (
                    start + window_index * episode_length,
                    start + (window_index + 1) * episode_length,
                )
                for window_index in range(num_windows)
            )
        return windows

    @staticmethod
    def build_split_epoch_blocks(
        *,
        num_episode_blocks: int,
        test_prop: float,
        validation_prop: float,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        """Assign complete episode blocks to deterministic random splits."""
        test_prop = _require_split_proportion(test_prop, "test_prop")
        validation_prop = _require_split_proportion(
            validation_prop, "validation_prop"
        )
        if test_prop + validation_prop >= 1.0:
            raise ValueError("test_prop + validation_prop must be < 1.0.")

        block_ids = np.arange(num_episode_blocks, dtype=np.int32)
        rng.shuffle(block_ids)
        num_test = int(np.floor(num_episode_blocks * test_prop))
        num_validation = int(np.floor(num_episode_blocks * validation_prop))
        num_train = num_episode_blocks - num_test - num_validation
        if num_train <= 0:
            raise ValueError(
                "Split configuration leaves no train episodes. "
                "Adjust test_prop and validation_prop."
            )

        return {
            "train": block_ids[:num_train],
            "test": block_ids[num_train : num_train + num_test],
            "validation": block_ids[num_train + num_test :],
        }

    def begin_epoch(self) -> None:
        raise NotImplementedError

    def get_split_episode_count(self, split: str = "train") -> int:
        split_name = self._validate_split(split)
        return int(self._split_epoch_blocks[split_name].size)

    def get_split_episode_ids(self, split: str = "train") -> tuple[int, ...]:
        """Return immutable source episode IDs in split-relative order."""
        raise NotImplementedError

    def set_split(self, split: str) -> None:
        self.split = self._validate_split(split)

    def _validate_split(self, split: str) -> str:
        if type(split) is not str or split not in SPLIT_NAMES:
            raise ValueError(
                f"Unsupported split {split!r}. Expected train, test, or validation."
            )
        if split not in self.allowed_splits:
            allowed = ", ".join(
                name for name in SPLIT_NAMES if name in self.allowed_splits
            )
            raise PermissionError(
                f"Split {split!r} is unavailable for this runtime purpose; "
                f"allowed splits: {allowed}."
            )
        return split

    def get_normalization_stats(
        self,
        split: str | None = None,
    ) -> dict[str, chex.Array]:
        raise NotImplementedError

    def close(self) -> None:
        """Release provider-owned resources."""


class GrainEpisodeProvider(BaseEpisodeProvider):
    """Serve compact profile-group episode batches through a Grain pipeline.

    Every batch leaf has shape ``(B, P_group, T)`` and dtype ``float32``.
    Static configured-agent and configured-device mappings stay outside Grain
    batches, so shared profiles are never expanded to target count.
    """

    def __init__(
        self,
        *,
        agent_configs: list[dict[str, Any]],
        profile_requirements: tuple[ProfileRequirement, ...],
        profile_data: dict[str, Any],
        episode_length: int,
        episodes_per_batch: int,
        test_prop: float = 0.2,
        validation_prop: float = 0.0,
        seed: int = 42,
        data_storage: str = "auto",
        allowed_splits: tuple[str, ...] = SPLIT_NAMES,
    ) -> None:
        super().__init__(allowed_splits=allowed_splits)
        if type(episode_length) is not int or episode_length <= 0:
            raise ValueError("episode_length must be a positive integer.")
        if type(episodes_per_batch) is not int or episodes_per_batch <= 0:
            raise ValueError("episodes_per_batch must be a positive integer.")

        if type(data_storage) is not str:
            raise TypeError("data_storage must be a string.")
        if data_storage not in DATA_STORAGE_OPTIONS:
            raise ValueError(
                f"data_storage must be one of {DATA_STORAGE_OPTIONS}, "
                f"got {data_storage!r}."
            )
        test_prop = _require_split_proportion(test_prop, "test_prop")
        validation_prop = _require_split_proportion(
            validation_prop, "validation_prop"
        )
        if test_prop + validation_prop >= 1.0:
            raise ValueError("test_prop + validation_prop must be < 1.0.")
        seed = _require_non_negative_integer(seed, "seed")

        self.episode_length = episode_length
        self.episodes_per_batch = episodes_per_batch
        self.test_prop = test_prop
        self.validation_prop = validation_prop
        self.seed = seed
        self.requested_data_storage = data_storage
        self._closed = False
        self._iterator = None
        self.signal_data: CompactProfileData = {}
        self._split_sources: dict[str, GrainEpisodeDataSource] = {}

        cached_profiles = load_cached_profile_data(
            agent_configs=agent_configs,
            profile_data=profile_data,
            profile_requirements=profile_requirements,
        )
        (
            self.timeline,
            loaded_signal_data,
            self.profile_plan,
            self.agent_layout,
            self.device_layouts,
            self.data_assignments,
            self.num_devices,
        ) = cached_profiles["data"]
        self.profile_cache_path = cached_profiles["path"]
        self.profile_cache_hit = cached_profiles["hit"]
        self.signal_data = loaded_signal_data
        flat_devices = flatten_config_devices(agent_configs)
        self.agent_signature = tuple(
            agent_config["agent_name"]
            for agent_config in agent_configs
        )
        profile_scales = np.ones((len(flat_devices),), dtype=np.float32)
        for group in self.profile_plan.groups:
            if group.requirement.target_kind == "device":
                profile_scales[group.target_indices] = group.scales
        self.device_signature = tuple(
            (
                device["agent_name"],
                device["device_name"],
                device["device_type"],
                float(profile_scales[device_index]),
            )
            for device_index, device in enumerate(flat_devices)
        )
        self.num_agents = len(self.agent_signature)
        num_steps = int(self.timeline.shape[0])
        if num_steps % self.episode_length != 0:
            raise ValueError(
                f"Dataset length {num_steps} must be divisible by "
                f"episode_length={self.episode_length}."
            )

        self.num_episode_blocks = num_steps // self.episode_length
        self.passive_net_max_abs_by_agent = cached_profiles[
            "passive_net_max_abs_by_agent"
        ]
        self.tariff_max_abs_by_agent = cached_profiles[
            "tariff_max_abs_by_agent"
        ]
        self.compact_bytes = sum(
            int(values.nbytes)
            for group_signals in self.signal_data.values()
            for values in group_signals.values()
        )
        self.episode_batch_bytes = sum(
            self.episodes_per_batch
            * self.episode_length
            * int(values.shape[0])
            * np.dtype(np.float32).itemsize
            for group_signals in self.signal_data.values()
            for values in group_signals.values()
        )
        self.data_storage = self._resolve_data_storage(
            data_storage,
            self.compact_bytes,
        )
        if self.data_storage == "memory":
            memory_signal_data = {
                group_name: {
                    signal_name: np.array(
                        values,
                        dtype=np.float32,
                        order="C",
                        copy=True,
                    )
                    for signal_name, values in group_signals.items()
                }
                for group_name, group_signals in self.signal_data.items()
            }
            self._close_memmaps(self.signal_data)
            self.signal_data = memory_signal_data
            for group_signals in self.signal_data.values():
                for values in group_signals.values():
                    values.setflags(write=False)

        self.rng = np.random.default_rng(self.seed)
        self._split_epoch_blocks = self.build_split_epoch_blocks(
            num_episode_blocks=self.num_episode_blocks,
            test_prop=self.test_prop,
            validation_prop=self.validation_prop,
            rng=self.rng,
        )
        if self.test_prop > 0.0 and not self._split_epoch_blocks["test"].size:
            raise ValueError(
                f"test_prop={self.test_prop} produces no test episodes from "
                f"{self.num_episode_blocks} episode blocks."
            )
        if (
            self.validation_prop > 0.0
            and not self._split_epoch_blocks["validation"].size
        ):
            raise ValueError(
                f"validation_prop={self.validation_prop} produces no validation "
                f"episodes from {self.num_episode_blocks} episode blocks."
            )
        self._split_sources = {
            split: GrainEpisodeDataSource(
                signal_data=self.signal_data,
                episode_length=self.episode_length,
                episode_ids=block_ids,
            )
            for split, block_ids in self._split_epoch_blocks.items()
        }
        self._normalization_stats = self._build_normalization_stats()

    @staticmethod
    def _resolve_data_storage(requested_storage: str, compact_bytes: int) -> str:
        if requested_storage == "auto":
            return "memory" if compact_bytes <= AUTO_MEMORY_LIMIT_BYTES else "disk"
        return requested_storage

    @staticmethod
    def _close_memmaps(signal_data: CompactProfileData) -> None:
        for group_signals in signal_data.values():
            for values in group_signals.values():
                if isinstance(values, np.memmap):
                    mmap_handle = getattr(values, "_mmap", None)
                    if mmap_handle is not None:
                        mmap_handle.close()

    @property
    def assignment_summary(self) -> str:
        return format_data_assignments(self.data_assignments)

    def begin_epoch(self) -> None:
        self._ensure_open()
        self._close_iterator()
        split_name = self._validate_split(self.split)
        split_ids = self._split_epoch_blocks[split_name].copy()
        if split_ids.size == 0:
            raise ValueError(f"The {split_name} split contains no episodes.")
        if split_ids.size > 1:
            self.rng.shuffle(split_ids)

        source = GrainEpisodeDataSource(
            signal_data=self.signal_data,
            episode_length=self.episode_length,
            episode_ids=split_ids,
        )
        dataset = grain.MapDataset.source(source)
        # Grain 0.2 global shuffle computes an expensive index permutation for
        # every repeated record. Shuffle once per iterator instead; training
        # aggregates vmapped rows, so their order does not affect the batch loss.
        dataset = dataset.repeat()
        dataset = dataset.batch(
            self.episodes_per_batch,
            drop_remainder=True,
        )
        # Each prefetched record is now one complete compact episode batch.
        read_options = grain.ReadOptions(
            num_threads=1,
            prefetch_buffer_size=1,
        )
        iter_dataset = dataset.to_iter_dataset(read_options)
        self._iterator = iter(iter_dataset)

    def __next__(self) -> EpisodeBatch:
        self._ensure_open()
        if self._iterator is None:
            raise RuntimeError("Call iter(provider) before requesting an episode batch.")

        raw_batch = next(self._iterator)
        batch: EpisodeBatch = {}
        for group_name, group_signals in self.signal_data.items():
            batch[group_name] = {}
            for signal_name, source_values in group_signals.items():
                values = np.asarray(raw_batch[group_name][signal_name])
                expected_shape = (
                    self.episodes_per_batch,
                    int(source_values.shape[0]),
                    self.episode_length,
                )
                if values.dtype != np.float32 or values.shape != expected_shape:
                    raise ValueError(
                        f"Grain batch {group_name}/{signal_name} has "
                        f"{values.dtype} {values.shape}, expected float32 "
                        f"{expected_shape}."
                    )
                # Grain's batch-size-one fast path can retain a strided view.
                contiguous = np.ascontiguousarray(values, dtype=np.float32)
                batch[group_name][signal_name] = jax.device_put(contiguous)
        return batch

    def get_episode(
        self,
        split_index: int,
        split: str = "test",
    ) -> CompactEpisode:
        """Return one split-relative episode with leaves shaped ``(P_group, T)``."""
        self._ensure_open()
        split_name = self._validate_split(split)
        split_index = _require_non_negative_integer(
            split_index, "split_index"
        )
        source = self._split_sources[split_name]
        episode = source[split_index]
        return {
            group_name: {
                signal_name: np.ascontiguousarray(values, dtype=np.float32)
                for signal_name, values in group_signals.items()
            }
            for group_name, group_signals in episode.items()
        }

    def get_split_episode_ids(self, split: str = "train") -> tuple[int, ...]:
        """Return immutable global episode-block IDs for one data split."""
        split_name = self._validate_split(split)
        return tuple(
            int(block_id) for block_id in self._split_epoch_blocks[split_name]
        )

    def _passive_net_demand_block(
        self,
        start: int,
        end: int,
    ) -> np.ndarray:
        """Aggregate demand minus solar as float32 ``(A, end - start)``."""
        agent_net_demand = np.zeros(
            (self.num_agents, end - start), dtype=np.float32
        )
        for group_name, sign in (("demand", 1.0), ("solar", -1.0)):
            layout = self.device_layouts.get(group_name)
            if layout is None:
                continue
            values = self.signal_data[group_name][group_name][
                layout["source_indices"], start:end
            ]
            with np.errstate(over="ignore", invalid="ignore"):
                scaled = values * layout["profile_scales"][:, None]
                np.add.at(
                    agent_net_demand,
                    layout["agent_indices"],
                    scaled * sign,
                )
        return agent_net_demand

    def _build_normalization_stats(self) -> dict[str, dict[str, chex.Array]]:
        """Fit agent tariff/net-demand and device temperature extrema by split."""
        stats_by_split: dict[str, dict[str, chex.Array]] = {}
        for split, block_ids in (
            ("train", self._split_epoch_blocks["train"]),
        ):
            if block_ids.size == 0:
                continue

            import_min = np.full((self.num_agents,), np.inf, dtype=np.float32)
            import_max = np.full((self.num_agents,), -np.inf, dtype=np.float32)
            export_min = np.full((self.num_agents,), np.inf, dtype=np.float32)
            export_max = np.full((self.num_agents,), -np.inf, dtype=np.float32)
            net_min = np.full((self.num_agents,), np.inf, dtype=np.float32)
            net_max = np.full((self.num_agents,), -np.inf, dtype=np.float32)
            agent_source_indices = self.agent_layout["source_indices"]
            agent_signals = self.signal_data[AGENT_DATA_GROUP]
            hp_layout = self.device_layouts.get("heat_pump")
            num_heat_pumps = (
                0 if hp_layout is None else len(hp_layout["device_indices"])
            )
            outdoor_min = np.zeros((num_heat_pumps,), dtype=np.float32)
            outdoor_max = np.zeros((num_heat_pumps,), dtype=np.float32)
            hp_source_min: np.ndarray | None = None
            hp_source_max: np.ndarray | None = None
            if hp_layout is not None:
                num_hp_sources = len(hp_layout["source_ids"])
                hp_source_min = np.full(
                    (num_hp_sources,), np.inf, dtype=np.float32
                )
                hp_source_max = np.full(
                    (num_hp_sources,), -np.inf, dtype=np.float32
                )

            for block_id in block_ids:
                start = int(block_id) * self.episode_length
                end = start + self.episode_length

                import_price = agent_signals["import_price"][
                    agent_source_indices, start:end
                ]
                export_price = agent_signals["export_price"][
                    agent_source_indices, start:end
                ]
                import_min = np.minimum(import_min, import_price.min(axis=1))
                import_max = np.maximum(import_max, import_price.max(axis=1))
                export_min = np.minimum(export_min, export_price.min(axis=1))
                export_max = np.maximum(export_max, export_price.max(axis=1))

                # One float32 (A, T) block preserves owner-wise semantics.
                agent_net_demand = self._passive_net_demand_block(start, end)
                net_min = np.minimum(net_min, agent_net_demand.min(axis=1))
                net_max = np.maximum(net_max, agent_net_demand.max(axis=1))

                if hp_layout is not None:
                    outdoor_temp = self.signal_data["heat_pump"]["outdoor_temp"][
                        :, start:end
                    ]
                    assert hp_source_min is not None
                    assert hp_source_max is not None
                    hp_source_min = np.minimum(
                        hp_source_min,
                        outdoor_temp.min(axis=1),
                    )
                    hp_source_max = np.maximum(
                        hp_source_max,
                        outdoor_temp.max(axis=1),
                    )

            if hp_layout is not None:
                assert hp_source_min is not None
                assert hp_source_max is not None
                outdoor_min = hp_source_min[hp_layout["source_indices"]]
                outdoor_max = hp_source_max[hp_layout["source_indices"]]

            stats_by_split[split] = {
                "import_price_min": jnp.asarray(import_min, dtype=jnp.float32),
                "import_price_max": jnp.asarray(import_max, dtype=jnp.float32),
                "export_price_min": jnp.asarray(export_min, dtype=jnp.float32),
                "export_price_max": jnp.asarray(export_max, dtype=jnp.float32),
                "net_demand_min": jnp.asarray(net_min, dtype=jnp.float32),
                "net_demand_max": jnp.asarray(net_max, dtype=jnp.float32),
                "outdoor_temp_min": jnp.asarray(outdoor_min, dtype=jnp.float32),
                "outdoor_temp_max": jnp.asarray(outdoor_max, dtype=jnp.float32),
            }
        return stats_by_split

    def get_normalization_stats(
        self,
        split: str | None = None,
    ) -> dict[str, chex.Array]:
        split_name = self._validate_split(
            self.split if split is None else split
        )
        if split_name != "train":
            raise PermissionError(
                "Normalization statistics are fitted on the training split only."
            )
        if split_name not in self._normalization_stats:
            raise ValueError(f"The {split_name} split contains no episodes.")
        return self._normalization_stats[split_name]

    def set_split(self, split: str) -> None:
        split_name = self._validate_split(split)
        self._close_iterator()
        self.split = split_name

    def _close_iterator(self) -> None:
        iterator = self._iterator
        self._iterator = None
        if iterator is not None:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("The episode provider is closed.")

    def close(self) -> None:
        """Close Grain readers and read-only persistent-cache memmaps."""
        if self._closed:
            return
        self._closed = True
        self._close_iterator()
        self._split_sources.clear()
        self._close_memmaps(self.signal_data)
        self.signal_data.clear()

    def __enter__(self) -> GrainEpisodeProvider:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_closed"):
            try:
                self.close()
            except Exception:
                # Destructors must not mask an active exception during shutdown.
                pass
