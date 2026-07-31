"""Dependency-light public Python API."""

from __future__ import annotations

from os import PathLike
from typing import Any


def load_config(config_path: str | PathLike[str]) -> Any:
    """Load and validate one Python experiment configuration."""
    from sageflex.utils.config_loader import load_config as _load_config

    return _load_config(config_path)


def make_env(config: Any, *, mode: str) -> Any:
    """Build one configured environment for training or evaluation."""
    from sageflex.envs.registry import make_env as _make_env

    return _make_env(config, mode=mode)


def train(config: Any) -> None:
    """Train one already-loaded experiment configuration."""
    from sageflex.experiments.training import run_training

    run_training(config)


def evaluate(
    config: Any,
    *,
    model_path: str | None = None,
    data_idx: int = 0,
    force_random_policy: bool = False,
) -> None:
    """Evaluate one already-loaded experiment configuration."""
    from sageflex.experiments.evaluation import run_evaluation

    run_evaluation(
        config,
        model_path=model_path,
        data_idx=data_idx,
        force_random_policy=force_random_policy,
    )
