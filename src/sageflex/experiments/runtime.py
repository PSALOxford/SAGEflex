"""Build one validated experiment runtime without mutating user config."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import TracebackType
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from sageflex.algorithms.api import (
    AlgorithmDefinition,
    EnvironmentMetadata,
    Learner,
    build_environment_metadata,
    require_algorithm_definition,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.data.verification import require_verified_data
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.networks.profiles import build_network_profile_requirements
from sageflex.envs.tools.interface import SAGEflexEnv
from sageflex.envs.tools.construction import (
    build_environment,
    require_environment_class,
    resolve_environment_profile_specs,
)


RuntimePurpose = Literal["training", "evaluation"]


@dataclass(frozen=True, slots=True)
class ResolvedExperiment:
    """Immutable host decisions shared by runtime and artifact metadata."""

    config: Any
    config_path: Path | None
    purpose: RuntimePurpose
    algorithm_definition: AlgorithmDefinition


@dataclass(slots=True)
class ExperimentRuntime:
    """Context-managed provider, environment, and optional training learner."""

    resolved: ResolvedExperiment
    episode_provider: GrainEpisodeProvider
    environment: SAGEflexEnv
    environment_metadata: EnvironmentMetadata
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
        self.episode_provider.close()


def build_experiment(
    config: Any,
    *,
    purpose: RuntimePurpose,
    config_path: str | Path | None = None,
    data_path: str | PathLike[str] | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> ExperimentRuntime:
    """Resolve data, environment, and algorithm once on the Python host."""
    if purpose not in ("training", "evaluation"):
        raise ValueError("purpose must be exactly 'training' or 'evaluation'.")
    config_path = config_path or getattr(config, "config_source_path", None)
    resolved_config_path = (
        None if config_path is None else Path(config_path).resolve()
    )
    profile_assignments = deepcopy(config.profile_assignments)
    configured_data_path = (
        Path(data_path).expanduser().resolve()
        if data_path is not None
        else resolve_config_data_path(
            config.data_path,
            config_path=resolved_config_path,
        )
    )
    profile_assignments["path"] = str(configured_data_path)
    algorithm_definition = require_algorithm_definition(config.algorithm)
    environment_class = require_environment_class(config)
    agent_spec, device_specs = resolve_environment_profile_specs(
        config,
        environment_class,
    )
    profile_requirements = (
        *build_profile_requirements(
            config.agent_configs,
            device_specs,
            agent_spec,
        ),
        *build_network_profile_requirements(config, environment_class),
    )
    require_verified_data(
        configured_data_path,
        profile_requirements,
        config_path=resolved_config_path,
    )
    episode_provider = GrainEpisodeProvider(
        agent_configs=config.agent_configs,
        profile_requirements=profile_requirements,
        profile_assignments=profile_assignments,
        episode_length=config.episode_length,
        num_parallel_envs=(
            config.num_parallel_envs if purpose == "training" else 1
        ),
        test_fraction=config.test_fraction,
        validation_fraction=config.validation_fraction,
        seed=config.training_episode_order_seed,
        allowed_splits=(
            ("train", "validation")
            if purpose == "training"
            else ("train", "test")
        ),
        data_storage=config.data_storage,
        saved_split_episode_ids=saved_split_episode_ids,
    )
    try:
        env = build_environment(
            config,
            data_split="train" if purpose == "training" else "test",
            episode_provider=episode_provider,
        )
        environment_metadata = build_environment_metadata(env)
        learner = (
            algorithm_definition.build_learner(config, env)
            if purpose == "training"
            else None
        )
    except BaseException:
        # Construction can be cancelled before a runtime context owns the provider.
        episode_provider.close()
        raise

    return ExperimentRuntime(
        resolved=ResolvedExperiment(
            config=config,
            config_path=resolved_config_path,
            purpose=purpose,
            algorithm_definition=algorithm_definition,
        ),
        episode_provider=episode_provider,
        environment=env,
        environment_metadata=environment_metadata,
        learner=learner,
    )
