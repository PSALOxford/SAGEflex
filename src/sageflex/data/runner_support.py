"""Build the configured agent/device profile episode provider."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .profile_schema import ProfileRequirement
from .providers import GrainEpisodeProvider


def build_episode_provider(
    *,
    agent_configs: list[dict[str, Any]],
    profile_requirements: tuple[ProfileRequirement, ...],
    profile_assignments: dict[str, Any],
    episode_length: int,
    num_parallel_envs: int,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
    purpose: Literal["training", "evaluation"],
    data_storage: str = "auto",
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> GrainEpisodeProvider:
    """Build the unified compact Grain episode provider."""
    if purpose == "training":
        allowed_splits = ("train", "validation")
    elif purpose == "evaluation":
        # Evaluation needs train only to reuse its fitted normalization.
        allowed_splits = ("train", "test")
    else:
        raise ValueError("purpose must be exactly 'training' or 'evaluation'.")
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=profile_requirements,
        profile_assignments=profile_assignments,
        episode_length=episode_length,
        num_parallel_envs=num_parallel_envs,
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
        seed=seed,
        data_storage=data_storage,
        allowed_splits=allowed_splits,
        saved_split_episode_ids=saved_split_episode_ids,
    )
