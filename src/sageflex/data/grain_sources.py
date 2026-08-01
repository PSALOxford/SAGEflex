"""Grain random-access source for compact agent and device episode data."""

from __future__ import annotations

import operator
from typing import TypeAlias

import grain
import numpy as np

from .profile_source import CompactProfileData


CompactEpisode: TypeAlias = dict[str, dict[str, np.ndarray]]


class GrainEpisodeDataSource(grain.sources.RandomAccessDataSource):
    """Read fixed-length compact episodes from ndarray or read-only memmap arrays."""

    def __init__(
        self,
        *,
        signal_data: CompactProfileData,
        episode_length: int,
        episode_ids: np.ndarray,
    ) -> None:
        self.signal_data = signal_data
        if isinstance(episode_length, bool):
            raise TypeError("episode_length must be an integer, not bool.")
        try:
            self.episode_length = operator.index(episode_length)
        except TypeError as error:
            raise TypeError("episode_length must be an integer.") from error
        if self.episode_length <= 0:
            raise ValueError("episode_length must be positive.")
        if not self.signal_data:
            raise ValueError("signal_data must contain at least one profile group.")

        raw_episode_ids = np.asarray(episode_ids)
        if raw_episode_ids.ndim != 1 or not np.issubdtype(
            raw_episode_ids.dtype, np.integer
        ):
            raise ValueError("episode_ids must be a one-dimensional integer array.")
        int32_max = np.iinfo(np.int32).max
        if raw_episode_ids.size and (
            int(raw_episode_ids.min()) < 0
            or int(raw_episode_ids.max()) > int32_max
        ):
            raise ValueError(
                "episode_ids must contain non-negative values representable as int32."
            )
        self.episode_ids = np.ascontiguousarray(raw_episode_ids, dtype=np.int32)

        num_steps: int | None = None
        for group_name, group_signals in self.signal_data.items():
            if not group_signals:
                raise ValueError(
                    f"signal_data[{group_name!r}] must contain at least one signal."
                )
            num_sources: int | None = None
            for signal_name, values in group_signals.items():
                if values.dtype != np.float32 or values.ndim != 2:
                    raise ValueError(
                        f"signal_data[{group_name!r}][{signal_name!r}] must be "
                        f"float32 with shape (P, L), got {values.dtype} {values.shape}."
                    )
                if values.shape[0] == 0 or values.shape[1] == 0:
                    raise ValueError(
                        f"signal_data[{group_name!r}][{signal_name!r}] must "
                        "contain at least one source and timestep."
                    )
                if num_sources is None:
                    num_sources = int(values.shape[0])
                elif int(values.shape[0]) != num_sources:
                    raise ValueError(
                        f"All {group_name!r} signals must share source count P."
                    )
                if num_steps is None:
                    num_steps = int(values.shape[1])
                elif int(values.shape[1]) != num_steps:
                    raise ValueError("All compact signal arrays must share length L.")

        assert num_steps is not None
        self.num_steps = num_steps
        self.num_episode_blocks = self.num_steps // self.episode_length
        if self.num_steps % self.episode_length != 0:
            raise ValueError(
                f"Dataset length {self.num_steps} must be divisible by "
                f"episode_length={self.episode_length}."
            )
        if self.episode_ids.size and (
            int(self.episode_ids.min()) < 0
            or int(self.episode_ids.max()) >= self.num_episode_blocks
        ):
            raise IndexError("episode_ids contains an out-of-range episode block.")

    def __len__(self) -> int:
        return int(self.episode_ids.size)

    def __getitem__(self, index: int) -> CompactEpisode:
        if index < 0 or index >= len(self):
            raise IndexError(f"Episode index out of range: {index}")

        block_id = int(self.episode_ids[index])
        start = block_id * self.episode_length
        end = start + self.episode_length
        return {
            group_name: {
                # Each record leaf is a float32 (P_group, T) ndarray or memmap view.
                signal_name: values[:, start:end]
                for signal_name, values in group_signals.items()
            }
            for group_name, group_signals in self.signal_data.items()
        }

    def __repr__(self) -> str:
        return (
            "GrainEpisodeDataSource("
            f"episodes={len(self)}, episode_length={self.episode_length})"
        )
