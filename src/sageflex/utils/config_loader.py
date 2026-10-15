"""Shared config loading helpers for training and evaluation runners."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import math
from os import PathLike
from pathlib import Path
from typing import Any, TypeVar

from sageflex.algorithms.api import require_algorithm_definition
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.data.profile_manifest import require_data_subpath
from sageflex.envs.tools.construction import require_environment_class
from sageflex.utils.local_imports import ProjectImports

ConfigT = TypeVar("ConfigT")


def _load_config_source(
    config_path: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    path = Path(config_path).resolve()
    local_source = path.parent / "local_source"
    import_root = local_source if local_source.is_dir() else path.parent
    project = ProjectImports(import_root)
    config_module = project.load_config(path)
    if hasattr(config_module, "algorithm_definition"):
        raise ValueError(
            "Module-level algorithm_definition was removed. Put the "
            "AlgorithmDefinition directly in config['algorithm']."
        )
    return dict(config_module.config), project.loaded_source_hashes


def _load_raw_config(config_path: str) -> dict[str, Any]:
    """Load only the serializable config mapping for tooling and sweeps."""
    raw_config, _ = _load_config_source(config_path)
    return raw_config


def _build_config(
    config_class: type[ConfigT],
    raw_config: dict[str, Any],
    *,
    config_source_path: str | None = None,
    loaded_source_hashes: dict[str, str] | None = None,
) -> ConfigT:
    field_names = {
        field.name
        for field in fields(config_class)
        if field.init and field.name not in {"config_source_path", "_loaded_source_hashes"}
    }
    if "episode_length" in raw_config:
        raise ValueError(
            "config.episode_length is derived from config.hours / config.dt; "
            "remove it from the config file."
        )
    if "episodes_per_batch" in raw_config:
        raise ValueError(
            "config.episodes_per_batch was renamed to "
            "config.num_parallel_envs; use only num_parallel_envs."
        )
    if "rollout_steps" in raw_config:
        raise ValueError(
            "config.rollout_steps was renamed to "
            "config.steps_per_environment_per_update; use only the explicit "
            "per-environment, per-update field."
        )
    if "constraint_mode" in raw_config:
        raise ValueError(
            "config.constraint_mode is derived from config.algorithm; remove "
            "it from the config file."
        )
    unknown_fields = sorted(set(raw_config) - field_names)
    if unknown_fields:
        raise ValueError(f"Unknown config fields: {unknown_fields}")
    if "selection_strategy" not in raw_config:
        raise ValueError(
            "config.selection_strategy must be declared explicitly as "
            "'validation' or 'final'."
        )
    missing_horizon = [
        name for name in ("hours", "dt") if name not in raw_config
    ]
    if missing_horizon:
        raise ValueError(
            "Config files must declare top-level hours and dt; missing="
            f"{missing_horizon}. episode_length is derived as hours / dt."
        )
    algorithm_definition = require_algorithm_definition(raw_config.get("algorithm"))
    if not issubclass(algorithm_definition.config_class, BaseTrainingConfig):
        raise TypeError(
            "AlgorithmDefinition.config_class must inherit BaseTrainingConfig."
        )
    if config_class is not algorithm_definition.config_class:
        raise TypeError(
            "Config loader selected a different AlgorithmDefinition.config_class: "
            f"{config_class.__name__} != "
            f"{algorithm_definition.config_class.__name__}."
        )
    values = deepcopy({
        name: value
        for name, value in raw_config.items()
        if name != "algorithm"
    })
    values["algorithm"] = algorithm_definition
    agent_configs = values.get("agent_configs")
    if agent_configs is None:
        raise ValueError("config.agent_configs must be provided in the config file.")
    if not isinstance(agent_configs, list) or not agent_configs:
        raise ValueError("config.agent_configs must be a non-empty list.")
    config = config_class(
        **values,
        config_source_path=config_source_path,
        _loaded_source_hashes=(
            {} if loaded_source_hashes is None else loaded_source_hashes
        ),
    )

    _validate_environment_and_profiles(config)
    _validate_run_schedule(config)
    _validate_constraints_and_outputs(config)

    return config


def load_config(config_path: str | PathLike[str]) -> Any:
    config_source_path = str(Path(config_path).resolve())
    raw_config, loaded_source_hashes = _load_config_source(config_source_path)
    algorithm_definition = require_algorithm_definition(raw_config.get("algorithm"))
    return _build_config(
        algorithm_definition.config_class,
        raw_config,
        config_source_path=config_source_path,
        loaded_source_hashes=loaded_source_hashes,
    )


def _validate_environment_and_profiles(config: BaseTrainingConfig) -> None:
    """Check the selected environment, horizon and explicit dataset assignment."""
    require_environment_class(config)

    if type(config.num_parallel_envs) is not int or config.num_parallel_envs < 1:
        if config.num_parallel_envs == 0:
            raise ValueError("config.num_parallel_envs must be set by the user.")
        raise ValueError("config.num_parallel_envs must be a positive integer.")

    if not isinstance(config.environment_options, dict):
        raise TypeError("config.environment_options must be a dict.")
    horizon_overrides = sorted({"hours", "dt"}.intersection(config.environment_options))
    if horizon_overrides:
        raise ValueError(
            "config hours and dt are top-level fields; remove these duplicate "
            f"environment_options entries: {horizon_overrides}."
        )
    if (
        config.algorithm.requires_complete_episodes
        and config.steps_per_environment_per_update != config.episode_length
    ):
        raise ValueError(
            f"Algorithm {config.algorithm_name!r} requires "
            "steps_per_environment_per_update == episode_length: each update "
            "fresh-resets its scenario, and published training metrics "
            "represent complete episodes."
        )

    require_data_subpath(config.data_path)
    if not isinstance(config.profile_assignments, dict) or not config.profile_assignments:
        raise ValueError(
            "config.profile_assignments must explicitly define profile assignments."
        )
    expected_profile_keys = {"assignment", "assignment_seed"}
    if set(config.profile_assignments) != expected_profile_keys:
        missing = sorted(expected_profile_keys - set(config.profile_assignments))
        unknown = sorted(set(config.profile_assignments) - expected_profile_keys)
        raise ValueError(
            "config.profile_assignments contains assignments only; "
            f"missing={missing}, unknown={unknown}. Put the package subpath in "
            "top-level config.data_path."
        )

    if type(config.data_storage) is not str or config.data_storage not in {
        "auto",
        "memory",
        "disk",
    }:
        raise ValueError(
            "config.data_storage must be 'auto', 'memory', or 'disk'."
        )



def _validate_run_schedule(config: BaseTrainingConfig) -> None:
    """Check random seeds, update intervals and policy-selection protocol."""
    for name in (
        "seed",
        "training_episode_order_seed",
        "evaluation_seed",
    ):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"config.{name} must be a non-negative integer.")
        # NumPy accepts wider data-order seeds; JAX keys must not change when
        # a power-flow backend enables x64, or alias a seed with x64 disabled.
        if name != "training_episode_order_seed" and value > 2**32 - 1:
            raise ValueError(f"config.{name} must fit in the uint32 range.")
    for name in (
        "updates_per_chunk",
        "checkpoint_interval_chunks",
        "validation_interval_chunks",
        "evaluation_batch_size",
    ):
        value = getattr(config, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"config.{name} must be a positive integer.")
    if config.max_resume_checkpoints is not None and (
        type(config.max_resume_checkpoints) is not int
        or config.max_resume_checkpoints <= 0
    ):
        raise ValueError("config.max_resume_checkpoints must be None or a positive integer.")
    if type(config.log_each_update) is not bool:
        raise TypeError("config.log_each_update must be bool.")
    if config.selection_strategy not in {"validation", "final"}:
        raise ValueError(
            "config.selection_strategy must be 'validation' or 'final'."
        )
    if type(config.validation_seeds) is not tuple:
        raise TypeError("config.validation_seeds must be a tuple of integers.")
    maximum_seed = 2**32 - 1
    if any(
        type(seed) is not int or not 0 <= seed <= maximum_seed
        for seed in config.validation_seeds
    ):
        raise ValueError(
            "config.validation_seeds must contain integers in the uint32 range."
        )
    if len(set(config.validation_seeds)) != len(config.validation_seeds):
        raise ValueError("config.validation_seeds must be unique.")
    if config.selection_strategy == "validation":
        if config.validation_fraction <= 0.0:
            raise ValueError(
                "config.selection_strategy='validation' requires "
                "config.validation_fraction > 0."
            )
        if not config.validation_seeds:
            raise ValueError(
                "config.selection_strategy='validation' requires at least one "
                "config.validation_seeds entry."
            )
    elif config.validation_fraction != 0.0:
        raise ValueError(
            "config.selection_strategy='final' requires config.validation_fraction=0."
        )
    elif config.validation_seeds:
        raise ValueError(
            "config.selection_strategy='final' requires empty "
            "config.validation_seeds."
        )


def _validate_constraints_and_outputs(config: BaseTrainingConfig) -> None:
    """Check constraint-mode options and local/optional remote run outputs."""
    constraint_mode = config.algorithm.constraint_mode
    if constraint_mode in ("soft", "hard"):
        if config.constraint_mode == "soft":
            if config.feasibility_tolerance is not None:
                raise ValueError(
                    "Soft-constrained RL does not use feasibility_tolerance."
                )
        else:
            if config.constraint_penalties:
                raise ValueError(
                    "Hard-constrained RL does not use constraint_penalties."
                )
            if (
                isinstance(config.feasibility_tolerance, bool)
                or not isinstance(config.feasibility_tolerance, (int, float))
                or not math.isfinite(float(config.feasibility_tolerance))
                or float(config.feasibility_tolerance) < 0.0
            ):
                raise ValueError(
                    "Hard-constrained RL requires a finite non-negative "
                    "feasibility_tolerance."
                )
    if not isinstance(config.runs_directory, str) or not config.runs_directory:
        raise ValueError("config.runs_directory must be a non-empty string.")
    if config.run_name is not None and (
        not isinstance(config.run_name, str) or not config.run_name
    ):
        raise ValueError("config.run_name must be None or a non-empty string.")
    if config.run_name is not None and (
        config.run_name in {".", ".."}
        or "/" in config.run_name
        or "\\" in config.run_name
    ):
        raise ValueError("config.run_name must be one filesystem name.")
    if config.tracking_mode not in {"disabled", "offline", "online"}:
        raise ValueError(
            "config.tracking_mode must be 'disabled', 'offline', or 'online'."
        )
    if not isinstance(config.tracking_project, str) or not config.tracking_project:
        raise ValueError("config.tracking_project must be non-empty text.")
    if config.tracking_entity is not None and (
        not isinstance(config.tracking_entity, str) or not config.tracking_entity
    ):
        raise ValueError("config.tracking_entity must be non-empty text or None.")
    if config.tracking_mode != "disabled" and config.tracking_entity is None:
        raise ValueError(
            "W&B offline/online tracking requires an explicit tracking_entity."
        )
