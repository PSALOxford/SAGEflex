"""Dependency-light public Python API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import TracebackType
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from sageflex.algorithms.api import TrainingResult
    from sageflex.data.providers import BaseEpisodeProvider
    from sageflex.evaluation.policy import EvaluationMode, EvaluationResult
    from sageflex.algorithms.api import (
        AlgorithmDefinition,
        EnvironmentMetadata,
        Learner,
    )
    from sageflex.data.providers import GrainEpisodeProvider
    from sageflex.env_tools.interface import SAGEflexEnv
    from sageflex.algorithm_tools.sweeps import SweepSelection


RuntimePurpose = Literal["training", "evaluation"]


@dataclass(slots=True)
class ExperimentRuntime:
    """One config, provider, environment and optional learner on the host."""

    config: Any
    config_path: Path | None
    purpose: RuntimePurpose
    algorithm_definition: AlgorithmDefinition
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


def load_config(config_path: str | PathLike[str]) -> Any:
    """Load and validate one Python experiment configuration."""
    from sageflex.algorithm_tools.configuration import load_config as _load_config

    return _load_config(config_path)


def build_environment(
    config: Any,
    *,
    data_split: str,
    episode_provider: BaseEpisodeProvider,
) -> SAGEflexEnv:
    """Build one configured environment for training or evaluation."""
    return config.environment(
        agent_configs=config.agent_configs,
        hours=config.hours,
        dt=config.dt,
        data_split=data_split,
        network_name=config.network_name,
        action_type=config.action_type,
        discrete_action_bins=config.discrete_action_bins,
        episode_provider=episode_provider,
        **config.environment_options,
    )


def build_experiment(
    config: Any,
    *,
    purpose: RuntimePurpose,
    config_path: str | Path | None = None,
    data_path: str | PathLike[str] | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> ExperimentRuntime:
    """Resolve data, environment, and algorithm once on the Python host."""
    from sageflex.algorithms.api import build_environment_metadata
    from sageflex.data.providers import GrainEpisodeProvider
    from sageflex.data.profile_manifest import resolve_config_data_path
    from sageflex.data.verification import require_verified_data
    from sageflex.data.assignments import build_profile_requirements
    from sageflex.networks.profiles import build_network_profile_requirements

    config_path = config_path or getattr(config, "config_source_path", None)
    resolved_config_path = None if config_path is None else Path(config_path).resolve()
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
    algorithm_definition = config.algorithm
    environment_class = config.environment
    agent_spec, device_specs = (
        environment_class.agent_spec,
        environment_class.device_specs,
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
        num_parallel_envs=(config.num_parallel_envs if purpose == "training" else 1),
        test_fraction=config.test_fraction,
        validation_fraction=config.validation_fraction,
        seed=config.training_episode_order_seed,
        allowed_splits=(
            ("train", "validation") if purpose == "training" else ("train", "test")
        ),
        data_storage=config.data_storage,
        saved_split_episode_ids=saved_split_episode_ids,
    )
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

    return ExperimentRuntime(
        config=config,
        config_path=resolved_config_path,
        purpose=purpose,
        algorithm_definition=algorithm_definition,
        episode_provider=episode_provider,
        environment=env,
        environment_metadata=environment_metadata,
        learner=learner,
    )


def train(
    config: Any,
    *,
    config_path: str | None = None,
    resume_from: str | None = None,
    resume_options: Mapping[str, Any] | None = None,
) -> TrainingResult:
    """Train one loaded configuration.

    ``resume_options`` overrides run operations only.
    """
    from sageflex.algorithm_tools.training import run_training

    return run_training(
        config,
        config_path=config_path,
        resume_from=resume_from,
        resume_options=resume_options,
    )


def evaluate(
    run_directory: str | PathLike[str],
    *,
    evaluation_seeds: tuple[int, ...] | None = None,
    mode: EvaluationMode = "independent",
    deterministic: bool = True,
    max_episodes: int | None = None,
    data_path: str | PathLike[str] | None = None,
) -> EvaluationResult:
    """Evaluate the selected policy in one run directory."""
    from sageflex.evaluation.runs import run_evaluation

    return run_evaluation(
        run_directory,
        evaluation_seeds=evaluation_seeds,
        mode=mode,
        deterministic=deterministic,
        max_episodes=max_episodes,
        data_path=data_path,
    )


def plot_dispatch(
    run_directory: str | PathLike[str],
    *,
    evaluation_seed: int | None = None,
    episode_index: int = 0,
    output_path: str | PathLike[str] | None = None,
    data_path: str | PathLike[str] | None = None,
) -> Path:
    """Plot one selected-policy episode from the latest test evaluation."""
    from sageflex.evaluation.runs import plot_dispatch as _plot_dispatch

    return _plot_dispatch(
        run_directory,
        evaluation_seed=evaluation_seed,
        episode_index=episode_index,
        output_path=output_path,
        data_path=data_path,
    )


def plot_dispatches(
    run_directory: str | PathLike[str],
    *,
    episode_indices: Sequence[int],
    evaluation_seed: int | None = None,
    output_paths: Sequence[str | PathLike[str]] | None = None,
    data_path: str | PathLike[str] | None = None,
    agents: list[str] | None = None,
) -> tuple[Path, ...]:
    """Plot multiple evaluated episodes, constructing the experiment only once."""
    from sageflex.evaluation.runs import plot_dispatches as _plot_dispatches

    return _plot_dispatches(
        run_directory,
        episode_indices=episode_indices,
        evaluation_seed=evaluation_seed,
        output_paths=output_paths,
        data_path=data_path,
        agents=agents,
    )


def sweep(
    spec_path: str | PathLike[str],
    *,
    output_directory: str | PathLike[str] | None = None,
    final_evaluation: bool = True,
) -> SweepSelection:
    """Run a new local validation-selected sweep."""
    from sageflex.algorithm_tools.sweeps import run_sweep_file

    return run_sweep_file(
        spec_path,
        output_directory=output_directory,
        final_evaluation=final_evaluation,
    )
