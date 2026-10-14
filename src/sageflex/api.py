"""Dependency-light public Python API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sageflex.algorithms.api import TrainingResult
    from sageflex.data.providers import BaseEpisodeProvider
    from sageflex.envs.tools.env_base import SAGEflexBase
    from sageflex.experiments.evaluator import EvaluationMode, EvaluationResult
    from sageflex.experiments.runtime import ExperimentRuntime, RuntimePurpose
    from sageflex.experiments.sweeps import SweepSelection


def load_config(config_path: str | PathLike[str]) -> Any:
    """Load and validate one Python experiment configuration."""
    from sageflex.utils.config_loader import load_config as _load_config

    return _load_config(config_path)


def build_environment(
    config: Any,
    *,
    data_split: str,
    episode_provider: BaseEpisodeProvider,
) -> SAGEflexBase:
    """Build one configured environment for training or evaluation."""
    from sageflex.envs.tools.construction import build_environment as _build_environment

    return _build_environment(
        config,
        data_split=data_split,
        episode_provider=episode_provider,
    )


def build_experiment(
    config: Any,
    *,
    purpose: RuntimePurpose,
    data_path: str | PathLike[str] | None = None,
) -> ExperimentRuntime:
    """Build one context-managed runtime without mutating ``config``."""
    from sageflex.experiments.runtime import build_experiment as _build

    return _build(config, purpose=purpose, data_path=data_path)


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
    from sageflex.experiments.training import run_training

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
    from sageflex.experiments.evaluation import run_evaluation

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
    from sageflex.experiments.dispatch import plot_dispatch as _plot_dispatch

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
    from sageflex.experiments.dispatch import plot_dispatches as _plot_dispatches

    return _plot_dispatches(
        run_directory, episode_indices=episode_indices,
        evaluation_seed=evaluation_seed, output_paths=output_paths,
        data_path=data_path, agents=agents,
    )


def sweep(
    spec_path: str | PathLike[str],
    *,
    output_directory: str | PathLike[str] | None = None,
    final_evaluation: bool = True,
) -> SweepSelection:
    """Run or resume a local validation-selected sweep."""
    from sageflex.experiments.sweep_runner import run_sweep_file

    return run_sweep_file(
        spec_path,
        output_directory=output_directory,
        final_evaluation=final_evaluation,
    )
