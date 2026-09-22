"""Compact Grain episode provider for configured agent and device CSV data."""

from __future__ import annotations

import math
from numbers import Real
import operator
from types import TracebackType
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import chex
import grain
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.errors import DatasetSplitAccessError

from .grain_sources import CompactEpisode, GrainEpisodeDataSource
from .profile_cache import load_cached_profile_data
from .profile_source import (
    AGENT_DATA_GROUP,
    CompactProfileData,
    aggregate_agent_net_demand_profiles,
    flatten_config_devices,
    format_data_assignments,
)
from .profile_schema import ProfileRequirement, ResolvedProfilePlan
from .scenario import (
    DatasetIdentity,
    Episode,
    EpisodeBatch,
    EpisodeMetadata,
    EpisodeBatchWithMetadata,
    EpisodeScheduleSnapshot,
)


AgentStructureSignature: TypeAlias = tuple[str, ...]
DeviceStructureSignature: TypeAlias = tuple[tuple[str, str, str, float], ...]

AUTO_MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
DATA_STORAGE_OPTIONS = ("auto", "memory", "disk")
SPLIT_NAMES = ("train", "validation", "test")


def _require_split_fraction(value: object, name: str) -> float:
    """Require an exact finite real split fraction in ``[0, 1)``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar, not {value!r}.")
    fraction = float(value)
    if not math.isfinite(fraction):
        raise ValueError(f"{name} must be finite.")
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"{name} must be in [0, 1).")
    return fraction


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


def _require_positive_integer(value: object, name: str) -> int:
    integer = _require_non_negative_integer(value, name)
    if integer == 0:
        raise ValueError(f"{name} must be positive.")
    return integer


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be bool, not {value!r}.")
    return value


class EpisodeBatchIterator:
    """Grain-backed iterator with an explicit, resumable episode-ID schedule."""

    def __init__(
        self,
        provider: GrainEpisodeProvider,
        snapshot: EpisodeScheduleSnapshot,
    ) -> None:
        provider._ensure_open()
        self._provider = provider
        self._closed = False
        self._grain_iterator = None
        self._restore_fields(snapshot)
        self._start_grain_reader()
        if self._grain_iterator is not None:
            provider._episode_batch_iterators.add(self)

    def _restore_fields(self, snapshot: EpisodeScheduleSnapshot) -> None:
        if type(snapshot) is not EpisodeScheduleSnapshot:
            raise TypeError("snapshot must be an EpisodeScheduleSnapshot.")
        self.split = self._provider._validate_split(snapshot.split)
        self.batch_size = _require_positive_integer(
            snapshot.batch_size, "snapshot.batch_size"
        )
        self.seed = _require_non_negative_integer(
            snapshot.seed, "snapshot.seed"
        )
        self.shuffle = _require_bool(snapshot.shuffle, "snapshot.shuffle")
        self.repeat = _require_bool(snapshot.repeat, "snapshot.repeat")
        self.cursor = _require_non_negative_integer(
            snapshot.cursor, "snapshot.cursor"
        )
        self.repeat_count = _require_non_negative_integer(
            snapshot.repeat_count, "snapshot.repeat_count"
        )

        if type(snapshot.order) is not tuple or not snapshot.order:
            raise ValueError("snapshot.order must be a non-empty tuple.")
        order = tuple(
            _require_non_negative_integer(block_id, "snapshot.order item")
            for block_id in snapshot.order
        )
        split_ids = self._provider.get_split_episode_ids(self.split)
        if self.split != "train":
            if self.shuffle:
                raise ValueError(
                    "Validation and test snapshots must set shuffle=False."
                )
            if self.repeat:
                raise ValueError(
                    "Validation and test snapshots must set repeat=False."
                )
            if order != split_ids:
                raise ValueError(
                    "Validation and test snapshot.order must preserve the "
                    "canonical chronological episode IDs."
                )
        if len(order) != len(set(order)) or set(order) != set(split_ids):
            raise ValueError(
                "snapshot.order must be a permutation of the selected split IDs."
            )
        if self.repeat and self.cursor >= len(order):
            raise ValueError(
                "A repeating snapshot cursor must index snapshot.order."
            )
        elif self.cursor > len(order):
            raise ValueError(
                "A finite snapshot cursor cannot exceed snapshot.order length."
            )
        if not self.repeat and self.repeat_count != 0:
            raise ValueError("A finite snapshot must have repeat_count=0.")
        self.order = order

    def _start_grain_reader(self) -> None:
        if not self.repeat and self.cursor == len(self.order):
            return

        if self.repeat:
            scheduled_ids = (
                self.order[self.cursor :] + self.order[: self.cursor]
            )
        else:
            scheduled_ids = self.order[self.cursor :]

        source = GrainEpisodeDataSource(
            signal_data=self._provider._signal_data,
            episode_length=self._provider.episode_length,
            episode_ids=np.asarray(scheduled_ids, dtype=np.int32),
        )
        dataset = grain.MapDataset.source(source)
        if self.repeat:
            dataset = dataset.repeat()
        dataset = dataset.batch(
            self.batch_size,
            drop_remainder=self.repeat,
        )
        # This prefetcher joins its reader on close before the provider unmaps
        # the source arrays. The MapDataset executor's close is non-blocking.
        iter_dataset = dataset.to_iter_dataset(
            grain.ReadOptions(num_threads=0, prefetch_buffer_size=0)
        )
        iter_dataset = grain.experimental.ThreadPrefetchIterDataset(
            iter_dataset, prefetch_buffer_size=1,
        )
        self._grain_iterator = iter(iter_dataset)

    def __iter__(self) -> EpisodeBatchIterator:
        return self

    def __next__(self) -> EpisodeBatchWithMetadata:
        if self._closed:
            raise RuntimeError("The episode batch iterator is closed.")
        self._provider._ensure_open()
        if not self.repeat and self.cursor == len(self.order):
            raise StopIteration
        assert self._grain_iterator is not None

        row_count = (
            self.batch_size
            if self.repeat
            else min(self.batch_size, len(self.order) - self.cursor)
        )
        positions = (
            self.cursor + np.arange(row_count, dtype=np.int64)
        ) % len(self.order)
        block_ids = tuple(self.order[int(position)] for position in positions)
        raw_batch = next(self._grain_iterator)
        profiles = self._provider._convert_raw_batch(raw_batch, row_count)
        metadata = tuple(
            self._provider._metadata_for_block_id(block_id)
            for block_id in block_ids
        )

        next_cursor = self.cursor + row_count
        if self.repeat:
            self.repeat_count += next_cursor // len(self.order)
            self.cursor = next_cursor % len(self.order)
        else:
            self.cursor = next_cursor
            if self.cursor == len(self.order):
                # Keep the exhausted schedule available for snapshot/restore,
                # but do not retain readers until the whole provider closes.
                self._close_grain_reader()
        return EpisodeBatchWithMetadata(profiles=profiles, metadata=metadata)

    def snapshot(self) -> EpisodeScheduleSnapshot:
        """Return only the lightweight schedule state, never the Grain reader."""
        if self._closed:
            raise RuntimeError("The episode batch iterator is closed.")
        return EpisodeScheduleSnapshot(
            split=self.split,
            order=self.order,
            cursor=self.cursor,
            repeat_count=self.repeat_count,
            batch_size=self.batch_size,
            seed=self.seed,
            shuffle=self.shuffle,
            repeat=self.repeat,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_grain_reader()

    def _close_grain_reader(self) -> None:
        iterator = self._grain_iterator
        self._grain_iterator = None
        if iterator is not None:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
        self._provider._episode_batch_iterators.discard(self)


class BaseEpisodeProvider:
    """Base interface shared by dataset-backed episode providers."""

    agent_signature: AgentStructureSignature
    device_signature: DeviceStructureSignature
    profile_plan: ResolvedProfilePlan
    passive_net_max_abs_by_agent: chex.Array  # float32 (A,)
    tariff_max_abs_by_agent: chex.Array  # float32 (A,)
    # ``None`` is reserved for synthetic/custom providers without a manifest.
    interval_seconds: int | None = None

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
        test_fraction: float,
        validation_fraction: float,
    ) -> dict[str, np.ndarray]:
        """Split complete episode blocks into chronological train/validation/test."""
        test_fraction = _require_split_fraction(test_fraction, "test_fraction")
        validation_fraction = _require_split_fraction(
            validation_fraction, "validation_fraction"
        )
        if test_fraction + validation_fraction >= 1.0:
            raise ValueError("test_fraction + validation_fraction must be < 1.0.")

        num_test = int(np.floor(num_episode_blocks * test_fraction))
        num_validation = int(np.floor(num_episode_blocks * validation_fraction))
        num_train = num_episode_blocks - num_test - num_validation
        if num_train <= 0:
            raise ValueError(
                "Split configuration leaves no train episodes. "
                "Adjust test_fraction and validation_fraction."
            )

        return {
            "train": np.arange(0, num_train, dtype=np.int32),
            "validation": np.arange(
                num_train,
                num_train + num_validation,
                dtype=np.int32,
            ),
            "test": np.arange(
                num_train + num_validation,
                num_episode_blocks,
                dtype=np.int32,
            ),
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
            raise DatasetSplitAccessError(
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
        profile_assignments: dict[str, Any],
        episode_length: int,
        num_parallel_envs: int,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.0,
        seed: int = 42,
        data_storage: str = "auto",
        allowed_splits: tuple[str, ...] = SPLIT_NAMES,
        saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        super().__init__(allowed_splits=allowed_splits)
        if type(episode_length) is not int or episode_length <= 0:
            raise ValueError("episode_length must be a positive integer.")
        if type(num_parallel_envs) is not int or num_parallel_envs <= 0:
            raise ValueError("num_parallel_envs must be a positive integer.")

        if type(data_storage) is not str:
            raise TypeError("data_storage must be a string.")
        if data_storage not in DATA_STORAGE_OPTIONS:
            raise ValueError(
                f"data_storage must be one of {DATA_STORAGE_OPTIONS}, "
                f"got {data_storage!r}."
            )
        test_fraction = _require_split_fraction(test_fraction, "test_fraction")
        validation_fraction = _require_split_fraction(
            validation_fraction, "validation_fraction"
        )
        if test_fraction + validation_fraction >= 1.0:
            raise ValueError("test_fraction + validation_fraction must be < 1.0.")
        seed = _require_non_negative_integer(seed, "seed")

        self.episode_length = episode_length
        self.num_parallel_envs = num_parallel_envs
        self.test_fraction = test_fraction
        self.validation_fraction = validation_fraction
        self.seed = seed
        self.requested_data_storage = data_storage
        self._closed = False
        self._iterator: EpisodeBatchIterator | None = None
        self._episode_batch_iterators: set[EpisodeBatchIterator] = set()
        self._signal_data: CompactProfileData = {}
        self._split_sources: dict[str, GrainEpisodeDataSource] = {}

        cached_profiles = load_cached_profile_data(
            agent_configs=agent_configs,
            profile_assignments=profile_assignments,
            profile_requirements=profile_requirements,
            episode_length=episode_length,
        )
        (
            self.timeline,
            loaded_signal_data,
            self.profile_plan,
            self.agent_layout,
            self.device_layouts,
            self.data_assignments,
            self.num_devices,
        ) = cached_profiles["profile_data"]
        self.profile_cache_path = cached_profiles["path"]
        self.profile_cache_hit = cached_profiles["cache_hit"]
        self.cache_key = cached_profiles["cache_key"]
        self.dataset_root = cached_profiles["dataset_root"]
        self.dataset_identity: DatasetIdentity = cached_profiles[
            "dataset_identity"
        ]
        self.dataset_manifest_step = cached_profiles["manifest_step"]
        self.interval_seconds = cached_profiles["interval_seconds"]
        self._signal_data = loaded_signal_data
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
        segment_seconds = cached_profiles["independent_segment_seconds"]
        episode_seconds = self.episode_length * self.interval_seconds
        self._episode_metadata_by_block_id = tuple(
            EpisodeMetadata(
                source_block_id=block_id,
                timeline_start=int(
                    self.timeline[block_id * self.episode_length]
                ),
                timeline_end=int(
                    self.timeline[
                        (block_id + 1) * self.episode_length - 1
                    ]
                ),
                manifest_step=self.dataset_manifest_step,
                # Segment boundaries start at the first source row, not at a
                # particular value of its possibly offset integer time axis.
                independent_segment_id=(
                    None
                    if segment_seconds is None
                    else block_id * episode_seconds // segment_seconds
                ),
            )
            for block_id in range(self.num_episode_blocks)
        )
        self.passive_net_max_abs_by_agent = cached_profiles[
            "passive_net_max_abs_by_agent"
        ]
        self.tariff_max_abs_by_agent = cached_profiles[
            "tariff_max_abs_by_agent"
        ]
        self.compact_bytes = sum(
            int(values.nbytes)
            for group_signals in self._signal_data.values()
            for values in group_signals.values()
        )
        self.episode_batch_bytes = sum(
            self.num_parallel_envs
            * self.episode_length
            * int(values.shape[0])
            * np.dtype(np.float32).itemsize
            for group_signals in self._signal_data.values()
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
                for group_name, group_signals in self._signal_data.items()
            }
            self._close_memmaps(self._signal_data)
            self._signal_data = memory_signal_data
            for group_signals in self._signal_data.values():
                for values in group_signals.values():
                    values.setflags(write=False)

        self.rng = np.random.default_rng(self.seed)
        if saved_split_episode_ids is None:
            self._split_epoch_blocks = self.build_split_epoch_blocks(
                num_episode_blocks=self.num_episode_blocks,
                test_fraction=self.test_fraction,
                validation_fraction=self.validation_fraction,
            )
        else:
            self._split_epoch_blocks = (
                self._validate_saved_split_matches_current_dataset(
                    saved_split_episode_ids
                )
            )
        if self.test_fraction > 0.0 and not self._split_epoch_blocks["test"].size:
            raise ValueError(
                f"test_fraction={self.test_fraction} produces no test episodes from "
                f"{self.num_episode_blocks} episode blocks."
            )
        if (
            self.validation_fraction > 0.0
            and not self._split_epoch_blocks["validation"].size
        ):
            raise ValueError(
                f"validation_fraction={self.validation_fraction} produces no validation "
                f"episodes from {self.num_episode_blocks} episode blocks."
            )
        self._split_sources = {
            split: GrainEpisodeDataSource(
                signal_data=self._signal_data,
                episode_length=self.episode_length,
                episode_ids=block_ids,
            )
            for split, block_ids in self._split_epoch_blocks.items()
        }
        self._normalization_stats = self._build_normalization_stats()

    def _validate_saved_split_matches_current_dataset(
        self,
        saved_split_episode_ids: Mapping[str, Sequence[int]],
    ) -> dict[str, np.ndarray]:
        """Verify that a saved run still uses this dataset's canonical split.

        Resume, evaluation, and dispatch restore episode membership recorded in
        the original run artifact. This is a reproducibility check, not a split
        customisation hook: the saved membership must exactly match the split
        implied by the current dataset size and split proportions.
        """
        if not isinstance(saved_split_episode_ids, Mapping) or set(
            saved_split_episode_ids
        ) != set(SPLIT_NAMES):
            raise ValueError(
                "saved_split_episode_ids must contain exactly "
                f"{SPLIT_NAMES}."
            )
        expected_counts = {
            "test": int(np.floor(self.num_episode_blocks * self.test_fraction)),
            "validation": int(
                np.floor(self.num_episode_blocks * self.validation_fraction)
            ),
        }
        expected_counts["train"] = self.num_episode_blocks - sum(
            expected_counts.values()
        )
        splits: dict[str, np.ndarray] = {}
        for split in SPLIT_NAMES:
            values = tuple(saved_split_episode_ids[split])
            if any(type(value) is not int for value in values):
                raise TypeError(
                    "saved_split_episode_ids"
                    f"[{split!r}] must contain integers."
                )
            if len(values) != expected_counts[split]:
                raise ValueError(
                    "saved_split_episode_ids"
                    f"[{split!r}] has {len(values)} episodes; expected "
                    f"{expected_counts[split]}."
                )
            splits[split] = np.asarray(values, dtype=np.int32)

        all_ids = tuple(
            block_id
            for split in SPLIT_NAMES
            for block_id in splits[split].tolist()
        )
        if sorted(all_ids) != list(range(self.num_episode_blocks)):
            raise ValueError(
                "saved_split_episode_ids must assign every episode exactly once."
            )
        # Saved artifacts may restore the original membership, but they may not
        # redefine the chronological split protocol for the current dataset.
        expected = self.build_split_epoch_blocks(
            num_episode_blocks=self.num_episode_blocks,
            test_fraction=self.test_fraction,
            validation_fraction=self.validation_fraction,
        )
        if any(
            not np.array_equal(splits[split], expected[split])
            for split in SPLIT_NAMES
        ):
            raise ValueError(
                "saved_split_episode_ids must preserve chronological "
                "train/validation/test boundaries."
            )
        return splits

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
        shuffle = split_name == "train"
        if shuffle and split_ids.size > 1:
            self.rng.shuffle(split_ids)
        snapshot = EpisodeScheduleSnapshot(
            split=split_name,
            order=tuple(int(block_id) for block_id in split_ids),
            cursor=0,
            repeat_count=0,
            batch_size=self.num_parallel_envs,
            seed=self.seed,
            shuffle=shuffle,
            repeat=split_name == "train",
        )
        self._iterator = EpisodeBatchIterator(self, snapshot)

    def __next__(self) -> EpisodeBatch:
        self._ensure_open()
        if self._iterator is None:
            raise RuntimeError("Call iter(provider) before requesting an episode batch.")

        return next(self._iterator).profiles

    def batches(
        self,
        *,
        split: str,
        batch_size: int,
        seed: int,
        shuffle: bool,
        repeat: bool,
    ) -> EpisodeBatchIterator:
        """Create one explicit ID schedule and its Grain-backed batch reader."""
        split_name = self._validate_split(split)
        batch_size = _require_positive_integer(batch_size, "batch_size")
        seed = _require_non_negative_integer(seed, "seed")
        shuffle = _require_bool(shuffle, "shuffle")
        repeat = _require_bool(repeat, "repeat")
        if split_name != "train" and shuffle:
            raise ValueError(
                "Validation and test batches must set shuffle=False."
            )
        if split_name != "train" and repeat:
            raise ValueError(
                "Validation and test batches must set repeat=False."
            )
        order = np.asarray(
            self.get_split_episode_ids(split_name), dtype=np.int32
        )
        if order.size == 0:
            raise ValueError(f"The {split_name} split contains no episodes.")
        if shuffle and order.size > 1:
            np.random.default_rng(seed).shuffle(order)
        snapshot = EpisodeScheduleSnapshot(
            split=split_name,
            order=tuple(int(block_id) for block_id in order),
            cursor=0,
            repeat_count=0,
            batch_size=batch_size,
            seed=seed,
            shuffle=shuffle,
            repeat=repeat,
        )
        return EpisodeBatchIterator(self, snapshot)

    def snapshot(self) -> EpisodeScheduleSnapshot:
        """Snapshot the default iterator used by ``iter(provider)``."""
        self._ensure_open()
        if self._iterator is None:
            raise RuntimeError("Call iter(provider) before taking a snapshot.")
        return self._iterator.snapshot()

    def restore_batches(
        self,
        snapshot: EpisodeScheduleSnapshot,
    ) -> EpisodeBatchIterator:
        """Restore an explicit iterator without replacing the default reader."""
        self._ensure_open()
        if type(snapshot) is not EpisodeScheduleSnapshot:
            raise TypeError("snapshot must be an EpisodeScheduleSnapshot.")
        return EpisodeBatchIterator(self, snapshot)

    def restore(self, snapshot: EpisodeScheduleSnapshot) -> EpisodeBatchIterator:
        """Replace the default iterator with the exact saved ID schedule state."""
        self._ensure_open()
        self._close_iterator()
        self._iterator = self.restore_batches(snapshot)
        self.split = self._iterator.split
        return self._iterator

    def _convert_raw_batch(
        self,
        raw_batch: CompactEpisode,
        batch_size: int,
    ) -> EpisodeBatch:
        """Validate and transfer one compact Grain batch to the JAX device."""
        batch: EpisodeBatch = {}
        for group_name, group_signals in self._signal_data.items():
            batch[group_name] = {}
            for signal_name, source_values in group_signals.items():
                values = np.asarray(raw_batch[group_name][signal_name])
                expected_shape = (
                    batch_size,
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
                # A contiguous view can still reference the mapped file. Own
                # it before asynchronous transfer or CPU zero-copy aliasing:
                # provider.close() unmaps the source, not the returned batch.
                if self.data_storage == "disk" and np.shares_memory(
                    contiguous, source_values
                ):
                    contiguous = contiguous.copy()
                batch[group_name][signal_name] = jax.device_put(contiguous)
        return batch

    def get_episode_profiles(
        self,
        split_index: int,
        split: str = "test",
    ) -> CompactEpisode:
        """Return owned float32 ``(P_group, T)`` arrays, valid after close()."""
        self._ensure_open()
        split_name = self._validate_split(split)
        split_index = _require_non_negative_integer(
            split_index, "split_index"
        )
        source = self._split_sources[split_name]
        episode = source[split_index]
        return {
            group_name: {
                signal_name: np.array(values, dtype=np.float32, order="C", copy=True)
                for signal_name, values in group_signals.items()
            }
            for group_name, group_signals in episode.items()
        }

    def get_episode(self, *, split: str, index: int) -> Episode:
        """Return one split-relative episode and its real source metadata."""
        return Episode(
            profiles=self.get_episode_profiles(index, split),
            metadata=self.get_episode_metadata(index, split),
        )

    def contiguous(
        self,
        *,
        split: str,
        start: int,
        count: int,
    ) -> EpisodeBatchWithMetadata:
        """Return a chronological window within one continuous source segment.

        ``start`` is an offset into the selected split after sorting episodes by
        their real timeline start. The method never clamps or wraps.
        """
        split_name = self._validate_split(split)
        start_index = _require_non_negative_integer(start, "start")
        episode_count = _require_positive_integer(count, "count")
        split_ids = self._split_epoch_blocks[split_name]
        ordered_ids = sorted(
            (int(block_id) for block_id in split_ids),
            key=lambda block_id: self._metadata_for_block_id(
                block_id
            ).timeline_start,
        )
        end_index = start_index + episode_count
        if end_index > len(ordered_ids):
            raise IndexError(
                f"Chronological window [{start_index}, {end_index}) exceeds "
                f"the {split_name} split size {len(ordered_ids)}."
            )
        selected_ids = ordered_ids[start_index:end_index]
        metadata = tuple(
            self._metadata_for_block_id(block_id)
            for block_id in selected_ids
        )
        for previous, current in zip(metadata, metadata[1:], strict=False):
            if current.independent_segment_id != previous.independent_segment_id:
                raise ValueError(
                    "Selected window crosses independent source segments. "
                    "Use independent evaluation, select a window within one "
                    "segment, or provide continuous profile data."
                )
            if (
                current.manifest_step != previous.manifest_step
                or current.timeline_start
                != previous.timeline_end + previous.manifest_step
            ):
                raise ValueError(
                    "Selected episodes are not contiguous on the manifest "
                    "timeline."
                )

        positions = {
            int(block_id): index for index, block_id in enumerate(split_ids)
        }
        episodes = [
            self.get_episode_profiles(positions[block_id], split_name)
            for block_id in selected_ids
        ]
        profiles = {
            group_name: {
                signal_name: jnp.asarray(
                    np.stack(
                        [
                            episode[group_name][signal_name]
                            for episode in episodes
                        ],
                        axis=0,
                    ),
                    dtype=jnp.float32,
                )
                for signal_name in episodes[0][group_name]
            }
            for group_name in episodes[0]
        }
        return EpisodeBatchWithMetadata(profiles=profiles, metadata=metadata)

    def get_episode_metadata(
        self,
        split_index: int,
        split: str = "test",
    ) -> EpisodeMetadata:
        """Return real inclusive timeline bounds for one split-relative row."""
        self._ensure_open()
        split_name = self._validate_split(split)
        split_index = _require_non_negative_integer(
            split_index, "split_index"
        )
        split_ids = self._split_epoch_blocks[split_name]
        if split_index >= int(split_ids.size):
            raise IndexError(f"Episode index out of range: {split_index}")
        return self._metadata_for_block_id(int(split_ids[split_index]))

    def _metadata_for_block_id(self, block_id: int) -> EpisodeMetadata:
        return self._episode_metadata_by_block_id[block_id]

    def get_split_episode_ids(self, split: str = "train") -> tuple[int, ...]:
        """Return immutable global episode-block IDs for one data split."""
        split_name = self._validate_split(split)
        return tuple(
            int(block_id) for block_id in self._split_epoch_blocks[split_name]
        )

    @property
    def splits(self) -> dict[str, tuple[int, ...]]:
        """Return memberships for splits allowed by this runtime purpose."""
        return {
            split: tuple(int(block_id) for block_id in block_ids)
            for split, block_ids in self._split_epoch_blocks.items()
            if split in self.allowed_splits
        }

    @property
    def profile_shapes(self) -> dict[str, dict[str, tuple[int, ...]]]:
        """Expose profile shapes without exposing held-out signal values."""
        return {
            group_name: {
                signal_name: tuple(int(size) for size in values.shape)
                for signal_name, values in group_signals.items()
            }
            for group_name, group_signals in self._signal_data.items()
        }

    def _dataset_splits(self) -> dict[str, tuple[int, ...]]:
        """Return complete split identity only to provenance construction."""
        return {
            split: tuple(int(block_id) for block_id in block_ids)
            for split, block_ids in self._split_epoch_blocks.items()
        }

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
            agent_signals = self._signal_data[AGENT_DATA_GROUP]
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
                agent_net_demand = aggregate_agent_net_demand_profiles(
                    self._signal_data, self.profile_plan, start, end,
                )
                net_min = np.minimum(net_min, agent_net_demand.min(axis=1))
                net_max = np.maximum(net_max, agent_net_demand.max(axis=1))

                if hp_layout is not None:
                    outdoor_temp = self._signal_data["heat_pump"]["outdoor_temp"][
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
            raise DatasetSplitAccessError(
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
            iterator.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("The episode provider is closed.")

    def close(self) -> None:
        """Close Grain readers and read-only persistent-cache memmaps."""
        if self._closed:
            return
        self._closed = True
        self._close_iterator()
        for iterator in tuple(self._episode_batch_iterators):
            iterator.close()
        self._split_sources.clear()
        self._close_memmaps(self._signal_data)
        self._signal_data.clear()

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
