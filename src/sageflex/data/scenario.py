"""Portable episode identities and resumable host-side schedule metadata."""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TypeAlias

import chex


EpisodeBatch: TypeAlias = dict[str, dict[str, chex.Array]]
EpisodeStep: TypeAlias = dict[str, dict[str, chex.Array]]


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    """Portable identity of the manifest and required source CSV bytes."""

    dataset_id: str
    content_sha256: str
    portable: bool


@dataclass(frozen=True, slots=True)
class EpisodeMetadata:
    """Source block and inclusive real timeline bounds for one episode row.

    ``independent_segment_id`` identifies a source segment that cannot carry
    physical state into another segment; ``None`` means a continuous source.
    This metadata stays on the host, outside compiled profile arrays.
    """

    source_block_id: int
    timeline_start: int
    timeline_end: int
    manifest_step: int
    independent_segment_id: int | None = None


@dataclass(frozen=True)
class Episode:
    """One compact episode with profile leaves shaped ``float32 (P_group, T)``."""

    profiles: EpisodeBatch
    metadata: EpisodeMetadata

    def step(self, index: int) -> EpisodeStep:
        """Return one exact profile timestep with leaves ``float32 (P_group,)``."""
        return _slice_step(self.profiles, index, batched=False)


@dataclass(frozen=True, slots=True)
class EpisodeBatchWithMetadata:
    """One compact batch plus host metadata in exactly the same row order.

    Every profile leaf is ``float32`` with shape ``(B, P_group, T)``.
    ``metadata`` has length ``B`` and never enters a compiled JAX function.
    """

    profiles: EpisodeBatch
    metadata: tuple[EpisodeMetadata, ...]

    def step(self, index: int) -> EpisodeStep:
        """Return one timestep with leaves shaped ``float32 (B, P_group)``."""
        return _slice_step(self.profiles, index, batched=True)


@dataclass(frozen=True, slots=True)
class EpisodeScheduleSnapshot:
    """JSON-serializable state of one frozen episode-ID schedule."""

    split: str
    order: tuple[int, ...]
    cursor: int
    repeat_count: int
    batch_size: int
    seed: int
    shuffle: bool
    repeat: bool


def _slice_step(
    profiles: EpisodeBatch,
    index: int,
    *,
    batched: bool,
) -> EpisodeStep:
    if isinstance(index, bool):
        raise TypeError("Episode step index must be an integer, not bool.")
    try:
        step_index = operator.index(index)
    except TypeError as error:
        raise TypeError("Episode step index must be an integer.") from error
    leaves = [
        values
        for group_signals in profiles.values()
        for values in group_signals.values()
    ]
    if not leaves:
        raise ValueError("Episode profiles must contain at least one signal.")
    expected_rank = 3 if batched else 2
    episode_length = int(leaves[0].shape[-1])
    if step_index < 0 or step_index >= episode_length:
        raise IndexError(
            f"Episode step {step_index} is outside [0, {episode_length})."
        )
    if any(
        values.ndim != expected_rank
        or int(values.shape[-1]) != episode_length
        for values in leaves
    ):
        raise ValueError("Episode profile leaves have inconsistent shapes.")
    return {
        group_name: {
            signal_name: values[..., step_index]
            for signal_name, values in group_signals.items()
        }
        for group_name, group_signals in profiles.items()
    }
