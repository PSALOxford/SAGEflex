"""Portable episode identities and resumable host-side schedule metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import chex


class SAGEflexError(Exception):
    """Base class for errors raised by SAGEflex public workflows."""


class DatasetSplitAccessError(SAGEflexError, ValueError):
    """The runtime purpose does not permit access to this dataset split."""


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

    def require_continuation_of(self, previous: EpisodeMetadata) -> None:
        """Only adjacent rows in one source segment may share physical state."""
        if self.independent_segment_id != previous.independent_segment_id:
            raise ValueError("Selected window crosses independent source segments.")
        if (
            self.source_block_id != previous.source_block_id + 1
            or self.manifest_step != previous.manifest_step
            or self.timeline_start != previous.timeline_end + previous.manifest_step
        ):
            raise ValueError("Selected episodes are not contiguous on the manifest timeline.")


@dataclass(frozen=True)
class Episode:
    """One compact episode with profile leaves shaped ``float32 (P_group, T)``."""

    profiles: EpisodeBatch
    metadata: EpisodeMetadata

    def step(self, index: int) -> EpisodeStep:
        """Return one exact profile timestep with leaves ``float32 (P_group,)``."""
        return {
            group: {name: values[..., index] for name, values in signals.items()}
            for group, signals in self.profiles.items()
        }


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
        return {
            group: {name: values[..., index] for name, values in signals.items()}
            for group, signals in self.profiles.items()
        }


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
