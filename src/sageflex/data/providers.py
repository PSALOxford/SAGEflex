"""Compact Grain episode provider for configured agent and device CSV data."""

from __future__ import annotations

import operator
from types import TracebackType
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

import chex
import grain
import jax
import jax.numpy as jnp
import numpy as np

from .grain_sources import CompactEpisode, GrainEpisodeDataSource
from .profile_cache import load_cached_profile_data
from .profile_source import (
    AGENT_DATA_GROUP,
    CompactProfileData,
    agent_net_demand_profile_extrema,
    flatten_config_devices,
    format_data_assignments,
)
from .profile_schema import ProfileRequirement, ResolvedProfilePlan
from .scenario import (
    DatasetSplitAccessError,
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
        self._pending_batch: EpisodeBatchWithMetadata | None = None
        self._restore_fields(snapshot)
        self._start_grain_reader()
        if self._grain_iterator is not None:
            provider._episode_batch_iterators.add(self)

    def _restore_fields(self, snapshot: EpisodeScheduleSnapshot) -> None:
        self.split = snapshot.split
        self.batch_size = snapshot.batch_size
        self.seed = snapshot.seed
        self.shuffle = snapshot.shuffle
        self.repeat = snapshot.repeat
        self.cursor = snapshot.cursor
        self.repeat_count = snapshot.repeat_count
        self.order = snapshot.order

    def _start_grain_reader(self) -> None:
        if not self.repeat and self.cursor == len(self.order):
            return

        if self.repeat:
            scheduled_ids = self.order[self.cursor :] + self.order[: self.cursor]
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
            iter_dataset,
            prefetch_buffer_size=1,
        )
        self._grain_iterator = iter(iter_dataset)

    def __iter__(self) -> EpisodeBatchIterator:
        return self

    def __next__(self) -> EpisodeBatchWithMetadata:
        batch = self.peek()
        self._pending_batch = None
        next_cursor = self.cursor + len(batch.metadata)
        if self.repeat:
            self.repeat_count += next_cursor // len(self.order)
            self.cursor = next_cursor % len(self.order)
        else:
            self.cursor = next_cursor
            if self.cursor == len(self.order):
                self._close_grain_reader()
        return batch

    def peek(self) -> EpisodeBatchWithMetadata:
        """Read the current batch without advancing its checkpointed schedule.

        Repeated calls retain the same arrays. ``next(iterator)`` consumes it;
        restoring a snapshot before consumption reads that same batch again.
        """
        if self._closed:
            raise RuntimeError("The episode batch iterator is closed.")
        self._provider._ensure_open()
        if not self.repeat and self.cursor == len(self.order):
            raise StopIteration
        if self._pending_batch is not None:
            return self._pending_batch
        assert self._grain_iterator is not None

        row_count = (
            self.batch_size
            if self.repeat
            else min(self.batch_size, len(self.order) - self.cursor)
        )
        positions = (self.cursor + np.arange(row_count, dtype=np.int64)) % len(
            self.order
        )
        block_ids = tuple(self.order[int(position)] for position in positions)
        raw_batch = next(self._grain_iterator)
        profiles = self._provider._convert_raw_batch(raw_batch)
        metadata = tuple(
            self._provider._metadata_for_block_id(block_id) for block_id in block_ids
        )

        self._pending_batch = EpisodeBatchWithMetadata(profiles=profiles, metadata=metadata)
        return self._pending_batch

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
        self._pending_batch = None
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
    dataset_identity: DatasetIdentity
    dataset_root: Path
    cache_key: str
    num_parallel_envs: int
    episode_length: int
    profile_cache_hit: bool
    data_storage: str
    compact_bytes: int
    episode_batch_bytes: int
    data_assignments: Any
    assignment_summary: str

    @property
    def dataset_splits(self) -> dict[str, tuple[int, ...]]:
        """All split IDs for saved-run identity, without held-out profiles."""
        raise NotImplementedError

    @property
    def profile_shapes(self) -> dict[str, dict[str, tuple[int, ...]]]:
        raise NotImplementedError

    def batches(self, *, split, batch_size, seed, shuffle, repeat) -> EpisodeBatchIterator:
        raise NotImplementedError

    def restore_batches(self, snapshot: EpisodeScheduleSnapshot) -> EpisodeBatchIterator:
        raise NotImplementedError

    def get_episode(self, *, split: str, index: int) -> Episode:
        """Return one split-relative episode and its real source metadata."""
        return Episode(
            profiles=self.get_episode_profiles(index, split),
            metadata=self.get_episode_metadata(index, split),
        )

    def get_episode_profiles(self, split_index: int, split: str = "test") -> CompactEpisode:
        """Return owned float32 source arrays shaped (source_count, T)."""
        raise NotImplementedError

    def get_episode_metadata(self, split_index: int, split: str = "test") -> EpisodeMetadata:
        raise NotImplementedError

    def contiguous(self, *, split: str, start: int, count: int) -> EpisodeBatchWithMetadata:
        """Read a chronological window within one continuous source segment."""
        raise NotImplementedError

    # ``None`` is reserved for synthetic/custom providers without a manifest.
    interval_seconds: int | None = None

    def __init__(
        self,
        *,
        allowed_splits: tuple[str, ...] = SPLIT_NAMES,
    ) -> None:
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
        test_fraction = float(test_fraction)
        validation_fraction = float(validation_fraction)

        num_test = int(np.floor(num_episode_blocks * test_fraction))
        num_validation = int(np.floor(num_episode_blocks * validation_fraction))
        num_train = num_episode_blocks - num_test - num_validation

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

        test_fraction = float(test_fraction)
        validation_fraction = float(validation_fraction)
        seed = int(operator.index(seed))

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
        profile_data = cached_profiles["profile_data"]
        self.timeline = profile_data.timeline
        self.profile_plan = profile_data.profile_plan
        self.data_assignments = profile_data.assignments
        self.num_devices = profile_data.num_devices
        self.profile_cache_path = cached_profiles["path"]
        self.profile_cache_hit = cached_profiles["cache_hit"]
        self.cache_key = cached_profiles["cache_key"]
        self.dataset_root = cached_profiles["dataset_root"]
        self.dataset_identity: DatasetIdentity = cached_profiles["dataset_identity"]
        self.dataset_manifest_step = cached_profiles["manifest_step"]
        self.interval_seconds = cached_profiles["interval_seconds"]
        self._signal_data = profile_data.signals
        flat_devices = flatten_config_devices(agent_configs)
        self.agent_signature = tuple(
            agent_config["agent_name"] for agent_config in agent_configs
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

        self.num_episode_blocks = num_steps // self.episode_length
        segment_seconds = cached_profiles["independent_segment_seconds"]
        episode_seconds = self.episode_length * self.interval_seconds
        self._episode_metadata_by_block_id = tuple(
            EpisodeMetadata(
                source_block_id=block_id,
                timeline_start=int(self.timeline[block_id * self.episode_length]),
                timeline_end=int(
                    self.timeline[(block_id + 1) * self.episode_length - 1]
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
        self.tariff_max_abs_by_agent = cached_profiles["tariff_max_abs_by_agent"]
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
            self._split_epoch_blocks = {
                split: np.asarray(saved_split_episode_ids[split], dtype=np.int32)
                for split in SPLIT_NAMES
            }
        self._split_sources = {
            split: GrainEpisodeDataSource(
                signal_data=self._signal_data,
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
        return format_data_assignments(self.data_assignments, max_targets=5)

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
            raise RuntimeError(
                "Call iter(provider) before requesting an episode batch."
            )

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
        batch_size = int(operator.index(batch_size))
        seed = int(operator.index(seed))
        if split_name != "train" and shuffle:
            raise ValueError("Validation and test batches must set shuffle=False.")
        if split_name != "train" and repeat:
            raise ValueError("Validation and test batches must set repeat=False.")
        order = np.asarray(self.get_split_episode_ids(split_name), dtype=np.int32)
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
    ) -> EpisodeBatch:
        """Transfer one compact Grain batch to the JAX device."""
        batch: EpisodeBatch = {}
        for group_name, group_signals in self._signal_data.items():
            batch[group_name] = {}
            for signal_name, source_values in group_signals.items():
                values = np.asarray(raw_batch[group_name][signal_name])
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
        split_index = int(operator.index(split_index))
        source = self._split_sources[split_name]
        episode = source[split_index]
        return {
            group_name: {
                signal_name: np.array(values, dtype=np.float32, order="C", copy=True)
                for signal_name, values in group_signals.items()
            }
            for group_name, group_signals in episode.items()
        }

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
        start_index = int(operator.index(start))
        episode_count = int(operator.index(count))
        split_ids = self._split_epoch_blocks[split_name]
        ordered_ids = sorted(
            (int(block_id) for block_id in split_ids),
            key=lambda block_id: self._metadata_for_block_id(block_id).timeline_start,
        )
        end_index = start_index + episode_count
        if end_index > len(ordered_ids):
            raise IndexError(
                f"Chronological window [{start_index}, {end_index}) exceeds "
                f"the {split_name} split size {len(ordered_ids)}."
            )
        selected_ids = ordered_ids[start_index:end_index]
        metadata = tuple(
            self._metadata_for_block_id(block_id) for block_id in selected_ids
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
                    "Selected episodes are not contiguous on the manifest timeline."
                )

        positions = {int(block_id): index for index, block_id in enumerate(split_ids)}
        episodes = [
            self.get_episode_profiles(positions[block_id], split_name)
            for block_id in selected_ids
        ]
        profiles = {
            group_name: {
                signal_name: jnp.asarray(
                    np.stack(
                        [episode[group_name][signal_name] for episode in episodes],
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
        split_index = int(operator.index(split_index))
        split_ids = self._split_epoch_blocks[split_name]
        if split_index >= int(split_ids.size):
            raise IndexError(f"Episode index out of range: {split_index}")
        return self._metadata_for_block_id(int(split_ids[split_index]))

    def _metadata_for_block_id(self, block_id: int) -> EpisodeMetadata:
        return self._episode_metadata_by_block_id[block_id]

    def get_split_episode_ids(self, split: str = "train") -> tuple[int, ...]:
        """Return immutable global episode-block IDs for one data split."""
        split_name = self._validate_split(split)
        return tuple(int(block_id) for block_id in self._split_epoch_blocks[split_name])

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

    @property
    def dataset_splits(self) -> dict[str, tuple[int, ...]]:
        """Return complete split identity only to provenance construction."""
        return {
            split: tuple(int(block_id) for block_id in block_ids)
            for split, block_ids in self._split_epoch_blocks.items()
        }

    def net_demand_extrema(self, profile_plan: ResolvedProfilePlan, *, split: str):
        """Return exact per-agent minima/maxima for a target mapping and split.

        Ownership and scales come from ``profile_plan``; source rows refer to
        this reader's bank. Fit observation statistics on ``split='train'``.
        Stable device summation uses float32 and bounded host memory.
        """
        split = self._validate_split(split)
        return agent_net_demand_profile_extrema(
            self._signal_data, profile_plan,
            [(int(block) * self.episode_length, (int(block) + 1) * self.episode_length)
             for block in self._split_epoch_blocks[split]],
        )

    def _build_normalization_stats(self) -> dict[str, dict[str, chex.Array]]:
        """Fit tariff, net-demand and temperature extrema on training episodes only."""
        training_block_ids = self._split_epoch_blocks["train"]
        if training_block_ids.size == 0:
            return {}

        agent_source_indices = self.profile_plan.group(AGENT_DATA_GROUP).source_rows
        agent_signals = self._signal_data[AGENT_DATA_GROUP]
        num_price_profiles = agent_signals["import_price"].shape[0]
        import_min = np.full(num_price_profiles, np.inf, dtype=np.float32)
        import_max = np.full(num_price_profiles, -np.inf, dtype=np.float32)
        export_min = np.full(num_price_profiles, np.inf, dtype=np.float32)
        export_max = np.full(num_price_profiles, -np.inf, dtype=np.float32)
        net_min, net_max = self.net_demand_extrema(self.profile_plan, split="train")
        heat_pump_plan = next(
            (
                group
                for group in self.profile_plan.groups
                if group.group == "heat_pump"
                and group.requirement.target_kind == "device"
            ),
            None,
        )
        num_heat_pumps = (
            0 if heat_pump_plan is None else len(heat_pump_plan.target_indices)
        )
        outdoor_min = np.zeros((num_heat_pumps,), dtype=np.float32)
        outdoor_max = np.zeros((num_heat_pumps,), dtype=np.float32)
        profile_temperature_min: np.ndarray | None = None
        profile_temperature_max: np.ndarray | None = None
        if heat_pump_plan is not None:
            num_temperature_profiles = len(heat_pump_plan.source_ids)
            profile_temperature_min = np.full(
                (num_temperature_profiles,), np.inf, dtype=np.float32
            )
            profile_temperature_max = np.full(
                (num_temperature_profiles,), -np.inf, dtype=np.float32
            )

        for block_id in training_block_ids:
            start = int(block_id) * self.episode_length
            end = start + self.episode_length

            import_price = agent_signals["import_price"][:, start:end]
            export_price = agent_signals["export_price"][:, start:end]
            import_min = np.minimum(import_min, import_price.min(axis=1))
            import_max = np.maximum(import_max, import_price.max(axis=1))
            export_min = np.minimum(export_min, export_price.min(axis=1))
            export_max = np.maximum(export_max, export_price.max(axis=1))

            if heat_pump_plan is not None:
                outdoor_temp = self._signal_data["heat_pump"]["outdoor_temp"][
                    :, start:end
                ]
                assert profile_temperature_min is not None
                assert profile_temperature_max is not None
                profile_temperature_min = np.minimum(
                    profile_temperature_min,
                    outdoor_temp.min(axis=1),
                )
                profile_temperature_max = np.maximum(
                    profile_temperature_max,
                    outdoor_temp.max(axis=1),
                )

        if heat_pump_plan is not None:
            assert profile_temperature_min is not None
            assert profile_temperature_max is not None
            outdoor_min = profile_temperature_min[heat_pump_plan.source_rows]
            outdoor_max = profile_temperature_max[heat_pump_plan.source_rows]

        training_statistics = {
            "import_price_min": jnp.asarray(
                import_min[agent_source_indices], dtype=jnp.float32
            ),
            "import_price_max": jnp.asarray(
                import_max[agent_source_indices], dtype=jnp.float32
            ),
            "export_price_min": jnp.asarray(
                export_min[agent_source_indices], dtype=jnp.float32
            ),
            "export_price_max": jnp.asarray(
                export_max[agent_source_indices], dtype=jnp.float32
            ),
            "net_demand_min": jnp.asarray(net_min, dtype=jnp.float32),
            "net_demand_max": jnp.asarray(net_max, dtype=jnp.float32),
            "outdoor_temp_min": jnp.asarray(outdoor_min, dtype=jnp.float32),
            "outdoor_temp_max": jnp.asarray(outdoor_max, dtype=jnp.float32),
        }
        return {"train": training_statistics}

    def get_normalization_stats(
        self,
        split: str | None = None,
    ) -> dict[str, chex.Array]:
        split_name = self._validate_split(self.split if split is None else split)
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
