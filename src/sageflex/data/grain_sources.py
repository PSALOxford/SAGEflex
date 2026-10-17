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
        self.episode_length = operator.index(episode_length)
        self.episode_ids = np.ascontiguousarray(episode_ids, dtype=np.int32)
        first_group = next(iter(signal_data.values()))
        first_signal = next(iter(first_group.values()))
        self.num_steps = int(first_signal.shape[1])
        self.num_episode_blocks = self.num_steps // self.episode_length

    def __len__(self) -> int:
        return int(self.episode_ids.size)

    def __getitem__(self, index: int) -> CompactEpisode:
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
