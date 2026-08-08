"""Build one validated experiment runtime without mutating user config."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from sageflex.algorithms.api import (
    AlgorithmEntry,
    EnvMetadata,
    Learner,
    build_env_metadata,
)
from sageflex.algorithms.catalog import get_algorithm
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.tools.interface import SAGEflexEnv
from sageflex.envs.tools.logic import DEFAULT_ENV_LOGIC
from sageflex.envs.tools.registry import make_env


RuntimePurpose = Literal["training", "evaluation"]


@dataclass(frozen=True, slots=True)
class ResolvedExperiment:
    """Immutable host decisions shared by runtime and artifact metadata."""

    config: Any
    config_path: Path | None
    purpose: RuntimePurpose
    algorithm: AlgorithmEntry


@dataclass(slots=True)
class ExperimentRuntime:
    """Context-managed provider, environment, and optional training learner."""

    resolved: ResolvedExperiment
    scenarios: GrainEpisodeProvider
    env: SAGEflexEnv
    metadata: EnvMetadata
    learner: Learner | None

    def __enter__(self) -> ExperimentRuntime:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def close(self) -> None:
        self.scenarios.close()


def build_experiment(
    config: Any,
    *,
    purpose: RuntimePurpose,
    config_path: str | Path | None = None,
    data_path: str | Path | None = None,
    split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> ExperimentRuntime:
    """Resolve data, environment, and algorithm once on the Python host."""
    if purpose not in ("training", "evaluation"):
        raise ValueError("purpose must be exactly 'training' or 'evaluation'.")
    config_path = config_path or getattr(config, "source_path", None)
    resolved_config_path = (
        None if config_path is None else Path(config_path).resolve()
    )
    profile_data = deepcopy(config.profile_data)
    profile_path_value = (
        data_path if data_path is not None else profile_data.get("path")
    )
    if not isinstance(profile_path_value, (str, Path)) or not str(
        profile_path_value
    ):
        raise ValueError("profile_data.path must be a non-empty filesystem path.")
    configured_data_path = Path(
        profile_path_value
    )
    if not configured_data_path.is_absolute():
        if resolved_config_path is None:
            raise ValueError(
                "A relative profile_data.path requires a file-backed config."
            )
        configured_data_path = (
            resolved_config_path.parent / configured_data_path
        ).resolve()
    profile_data["path"] = str(configured_data_path)
    entry = get_algorithm(config.algorithm)
    env_logic = config.env_kwargs.get("env_logic", DEFAULT_ENV_LOGIC)
    requirements = build_profile_requirements(
        config.agent_configs,
        env_logic.device_specs,
        env_logic.agent_spec,
    )
    provider = build_episode_provider(
        agent_configs=config.agent_configs,
        profile_requirements=requirements,
        profile_data=profile_data,
        episode_length=config.episode_length,
        episodes_per_batch=(
            config.episodes_per_batch if purpose == "training" else 1
        ),
        test_prop=config.test_prop,
        validation_prop=config.validation_prop,
        seed=config.split_seed,
        purpose=purpose,
        data_storage=config.data_storage,
        split_episode_ids=split_episode_ids,
    )
    try:
        env = make_env(
            config,
            mode="train" if purpose == "training" else "test",
            episode_provider=provider,
        )
        metadata = build_env_metadata(env)
        learner = entry.build(config, env) if purpose == "training" else None
    except Exception:
        provider.close()
        raise

    return ExperimentRuntime(
        resolved=ResolvedExperiment(
            config=config,
            config_path=resolved_config_path,
            purpose=purpose,
            algorithm=entry,
        ),
        scenarios=provider,
        env=env,
        metadata=metadata,
        learner=learner,
    )
