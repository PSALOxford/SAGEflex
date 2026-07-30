"""Compact Grain episode provider for configured per-device CSV data."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import TracebackType
from typing import Any, TypeAlias

import chex
import grain
import jax
import jax.numpy as jnp
import numpy as np

from .device_data import (
    CompactSignalData,
    format_device_assignments,
    load_device_data,
)
from .grain_sources import CompactEpisode, GrainEpisodeDataSource


EpisodeBatch: TypeAlias = dict[str, dict[str, chex.Array]]

AUTO_MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
DATA_STORAGE_OPTIONS = ("auto", "memory", "disk")


class BaseEpisodeProvider:
    """Base interface shared by dataset-backed episode providers."""

    def __init__(self) -> None:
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
        if test_prop < 0.0 or validation_prop < 0.0:
            raise ValueError("test_prop and validation_prop must be non-negative.")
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

    def set_split(self, split: str) -> None:
        self.split = self._validate_split(split)

    @staticmethod
    def _validate_split(split: str) -> str:
        split_name = str(split).strip().lower()
        if split_name not in {"train", "test", "validation"}:
            raise ValueError(
                f"Unsupported split {split!r}. Expected train, test, or validation."
            )
        return split_name

    def get_normalization_stats(
        self,
        split: str | None = None,
    ) -> dict[str, chex.Array]:
        raise NotImplementedError

    def close(self) -> None:
        """Release provider-owned resources."""


class GrainEpisodeProvider(BaseEpisodeProvider):
    """Serve compact per-type episode batches through a Grain pipeline.

    Every batch leaf has shape ``(B, P_type, T)`` and dtype ``float32``.
    Static configured-device mappings live in ``device_layouts`` and are never
    duplicated across episodes or included in a Grain batch.
    """

    def __init__(
        self,
        *,
        agent_configs: list[dict[str, Any]],
        device_data: dict[str, dict[str, Any]],
        episode_length: int,
        episodes_per_batch: int,
        test_prop: float = 0.2,
        validation_prop: float = 0.0,
        seed: int = 42,
        data_storage: str = "auto",
    ) -> None:
        super().__init__()
        if type(episode_length) is not int or episode_length <= 0:
            raise ValueError("episode_length must be a positive integer.")
        if type(episodes_per_batch) is not int or episodes_per_batch <= 0:
            raise ValueError("episodes_per_batch must be a positive integer.")

        requested_storage = str(data_storage).strip().lower()
        if requested_storage not in DATA_STORAGE_OPTIONS:
            raise ValueError(
                f"data_storage must be one of {DATA_STORAGE_OPTIONS}, "
                f"got {data_storage!r}."
            )

        self.episode_length = episode_length
        self.episodes_per_batch = episodes_per_batch
        self.test_prop = float(test_prop)
        self.validation_prop = float(validation_prop)
        self.seed = int(seed)
        self.requested_data_storage = requested_storage
        self._closed = False
        self._iterator = None
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self.signal_data: CompactSignalData = {}
        self._split_sources: dict[str, GrainEpisodeDataSource] = {}

        (
            self.timeline,
            loaded_signal_data,
            self.device_layouts,
            self.device_assignments,
        ) = load_device_data(
            agent_configs=agent_configs,
            device_data=device_data,
        )
        self.num_devices = len(self.device_assignments)
        num_steps = int(self.timeline.shape[0])
        if num_steps % self.episode_length != 0:
            raise ValueError(
                f"Dataset length {num_steps} must be divisible by "
                f"episode_length={self.episode_length}."
            )

        self.num_episode_blocks = num_steps // self.episode_length
        self.compact_bytes = sum(
            int(values.nbytes)
            for type_signals in loaded_signal_data.values()
            for values in type_signals.values()
        )
        self.episode_batch_bytes = sum(
            self.episodes_per_batch
            * self.episode_length
            * int(values.shape[0])
            * np.dtype(np.float32).itemsize
            for type_signals in loaded_signal_data.values()
            for values in type_signals.values()
        )
        self.data_storage = self._resolve_data_storage(
            requested_storage,
            self.compact_bytes,
        )
        if self.data_storage == "disk":
            self.signal_data = self._write_provider_memmaps(loaded_signal_data)
        else:
            self.signal_data = loaded_signal_data
            for type_signals in self.signal_data.values():
                for values in type_signals.values():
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

    def _write_provider_memmaps(
        self,
        signal_data: CompactSignalData,
    ) -> CompactSignalData:
        """Write compact arrays to a private temporary directory and reopen read-only."""
        temporary_directory = tempfile.TemporaryDirectory(
            prefix="sageflex-episode-data-"
        )
        mapped_data: CompactSignalData = {}
        try:
            root = Path(temporary_directory.name)
            for type_index, (device_type, type_signals) in enumerate(
                signal_data.items()
            ):
                mapped_data[device_type] = {}
                for signal_index, (signal_name, values) in enumerate(
                    type_signals.items()
                ):
                    array_path = root / f"{type_index}_{signal_index}.npy"
                    np.save(array_path, values, allow_pickle=False)
                    mapped = np.load(
                        array_path,
                        mmap_mode="r",
                        allow_pickle=False,
                    )
                    if mapped.dtype != np.float32 or mapped.shape != values.shape:
                        raise ValueError(
                            f"Invalid provider memmap for {device_type}/{signal_name}."
                        )
                    mapped_data[device_type][signal_name] = mapped
        except Exception:
            self._close_memmaps(mapped_data)
            temporary_directory.cleanup()
            raise

        self._temporary_directory = temporary_directory
        return mapped_data

    @staticmethod
    def _close_memmaps(signal_data: CompactSignalData) -> None:
        for type_signals in signal_data.values():
            for values in type_signals.values():
                if isinstance(values, np.memmap):
                    mmap_handle = getattr(values, "_mmap", None)
                    if mmap_handle is not None:
                        mmap_handle.close()

    @property
    def assignment_summary(self) -> str:
        return format_device_assignments(self.device_assignments)

    def begin_epoch(self) -> None:
        self._ensure_open()
        self._close_iterator()
        split_ids = self._split_epoch_blocks[self.split]
        if split_ids.size == 0:
            raise ValueError(f"The {self.split} split contains no episodes.")

        source = GrainEpisodeDataSource(
            signal_data=self.signal_data,
            episode_length=self.episode_length,
            episode_ids=split_ids,
        )
        dataset = grain.MapDataset.source(source)
        if len(source) > 1:
            shuffle_seed = int(
                self.rng.integers(0, 2**32, dtype=np.uint32)
            )
            dataset = dataset.shuffle(seed=shuffle_seed)
        # Repeat before batching so every yielded element has the fixed batch size,
        # including when a split size is not divisible by episodes_per_batch.
        dataset = dataset.repeat()

        if self.data_storage == "memory":
            read_options = grain.ReadOptions(
                num_threads=0,
                prefetch_buffer_size=0,
            )
        else:
            read_options = grain.ReadOptions(
                num_threads=2,
                prefetch_buffer_size=8,
            )
        iter_dataset = dataset.to_iter_dataset(read_options)
        iter_dataset = iter_dataset.batch(
            self.episodes_per_batch,
            drop_remainder=True,
        )
        self._iterator = iter(iter_dataset)

    def __next__(self) -> EpisodeBatch:
        self._ensure_open()
        if self._iterator is None:
            raise RuntimeError("Call iter(provider) before requesting an episode batch.")

        raw_batch = next(self._iterator)
        batch: EpisodeBatch = {}
        for device_type, type_signals in self.signal_data.items():
            batch[device_type] = {}
            for signal_name, source_values in type_signals.items():
                values = np.asarray(raw_batch[device_type][signal_name])
                expected_shape = (
                    self.episodes_per_batch,
                    int(source_values.shape[0]),
                    self.episode_length,
                )
                if values.dtype != np.float32 or values.shape != expected_shape:
                    raise ValueError(
                        f"Grain batch {device_type}/{signal_name} has "
                        f"{values.dtype} {values.shape}, expected float32 "
                        f"{expected_shape}."
                    )
                # Grain's batch-size-one fast path can retain a strided view.
                contiguous = np.ascontiguousarray(values, dtype=np.float32)
                batch[device_type][signal_name] = jax.device_put(contiguous)
        return batch

    def get_episode(
        self,
        split_index: int,
        split: str = "test",
    ) -> CompactEpisode:
        """Return one split-relative episode with leaves shaped ``(P_type, T)``."""
        self._ensure_open()
        split_name = self._validate_split(split)
        source = self._split_sources[split_name]
        episode = source[int(split_index)]
        return {
            device_type: {
                signal_name: np.ascontiguousarray(values, dtype=np.float32)
                for signal_name, values in type_signals.items()
            }
            for device_type, type_signals in episode.items()
        }

    def _build_normalization_stats(self) -> dict[str, dict[str, chex.Array]]:
        """Build global-device stats directly from compact source profiles."""
        stats_by_split: dict[str, dict[str, chex.Array]] = {}
        for split, block_ids in self._split_epoch_blocks.items():
            if block_ids.size == 0:
                continue

            import_min = np.zeros((self.num_devices,), dtype=np.float32)
            import_max = np.zeros((self.num_devices,), dtype=np.float32)
            export_min = np.zeros((self.num_devices,), dtype=np.float32)
            export_max = np.zeros((self.num_devices,), dtype=np.float32)
            net_min = np.zeros((self.num_devices,), dtype=np.float32)
            net_max = np.zeros((self.num_devices,), dtype=np.float32)
            outdoor_min = np.zeros((self.num_devices,), dtype=np.float32)
            outdoor_max = np.zeros((self.num_devices,), dtype=np.float32)

            for device_type, type_signals in self.signal_data.items():
                layout = self.device_layouts[device_type]
                device_indices = layout["device_indices"]
                source_indices = layout["source_indices"]
                num_sources = int(type_signals["demand"].shape[0])

                source_import_min = np.full(
                    (num_sources,), np.inf, dtype=np.float32
                )
                source_import_max = np.full(
                    (num_sources,), -np.inf, dtype=np.float32
                )
                source_export_min = np.full(
                    (num_sources,), np.inf, dtype=np.float32
                )
                source_export_max = np.full(
                    (num_sources,), -np.inf, dtype=np.float32
                )
                source_net_min = np.full(
                    (num_sources,), np.inf, dtype=np.float32
                )
                source_net_max = np.full(
                    (num_sources,), -np.inf, dtype=np.float32
                )
                source_outdoor_min = np.zeros(
                    (num_sources,), dtype=np.float32
                )
                source_outdoor_max = np.zeros(
                    (num_sources,), dtype=np.float32
                )
                has_outdoor_temp = "outdoor_temp" in type_signals
                if has_outdoor_temp:
                    source_outdoor_min.fill(np.inf)
                    source_outdoor_max.fill(-np.inf)

                for block_id in block_ids:
                    start = int(block_id) * self.episode_length
                    end = start + self.episode_length
                    import_price = type_signals["import_price"][:, start:end]
                    export_price = type_signals["export_price"][:, start:end]
                    net_demand = (
                        type_signals["demand"][:, start:end]
                        - type_signals["solar"][:, start:end]
                    )

                    source_import_min = np.minimum(
                        source_import_min,
                        import_price.min(axis=1),
                    )
                    source_import_max = np.maximum(
                        source_import_max,
                        import_price.max(axis=1),
                    )
                    source_export_min = np.minimum(
                        source_export_min,
                        export_price.min(axis=1),
                    )
                    source_export_max = np.maximum(
                        source_export_max,
                        export_price.max(axis=1),
                    )
                    source_net_min = np.minimum(
                        source_net_min,
                        net_demand.min(axis=1),
                    )
                    source_net_max = np.maximum(
                        source_net_max,
                        net_demand.max(axis=1),
                    )
                    if has_outdoor_temp:
                        outdoor_temp = type_signals["outdoor_temp"][:, start:end]
                        source_outdoor_min = np.minimum(
                            source_outdoor_min,
                            outdoor_temp.min(axis=1),
                        )
                        source_outdoor_max = np.maximum(
                            source_outdoor_max,
                            outdoor_temp.max(axis=1),
                        )

                import_min[device_indices] = source_import_min[source_indices]
                import_max[device_indices] = source_import_max[source_indices]
                export_min[device_indices] = source_export_min[source_indices]
                export_max[device_indices] = source_export_max[source_indices]
                net_min[device_indices] = source_net_min[source_indices]
                net_max[device_indices] = source_net_max[source_indices]
                outdoor_min[device_indices] = source_outdoor_min[source_indices]
                outdoor_max[device_indices] = source_outdoor_max[source_indices]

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
        split_name = self._validate_split(split or self.split)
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
        """Close Grain readers and provider-owned memmaps before deleting temp files."""
        if self._closed:
            return
        self._closed = True
        self._close_iterator()
        self._split_sources.clear()
        self._close_memmaps(self.signal_data)
        self.signal_data.clear()
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None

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
