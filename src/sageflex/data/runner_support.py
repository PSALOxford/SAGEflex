from __future__ import annotations

from pathlib import Path

from .providers import GrainEpisodeProvider, InMemoryEpisodeProvider


def resolve_validation_mode(requested_mode: str, episode_provider: str) -> str:
    if episode_provider == "grain":
        return "none"
    return requested_mode


def build_episode_provider(
    *,
    provider_name: str,
    data_path: Path,
    episodes_per_batch: int,
    num_devices: int,
    episode_length: int | None,
    artifacts_dir: Path | None = None,
):
    if provider_name == "grain":
        return GrainEpisodeProvider(
            data_path=data_path,
            episodes_per_batch=episodes_per_batch,
            num_devices=num_devices,
            episode_length=episode_length,
            artifacts_dir=artifacts_dir,
        )

    return InMemoryEpisodeProvider(
        num_devices=num_devices,
        episodes_per_batch=episodes_per_batch,
        episode_length=int(episode_length),
        data_path=data_path,
    )
