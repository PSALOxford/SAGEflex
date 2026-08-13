"""Shared config loading helpers for training and evaluation runners."""

from __future__ import annotations

import importlib.util
from copy import deepcopy
from dataclasses import fields
import math
from pathlib import Path
import sys
from typing import Any, TypeVar

from sageflex.algorithms.catalog import resolve_algorithm_entry
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.data.profile_manifest import require_data_subpath
from sageflex.envs.tools.construction import require_environment_class

ConfigT = TypeVar("ConfigT")


def _load_config_source(
    config_path: str,
) -> tuple[dict[str, Any], Any | None]:
    path = Path(config_path).resolve()
    local_source = path.parent / "local_source"
    import_root = local_source if local_source.is_dir() else path.parent
    isolated_modules = _local_source_module_names(import_root)
    previous_modules = {
        name: sys.modules.pop(name)
        for name in isolated_modules
        if name in sys.modules
    }
    previous_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(import_root))
    try:
        spec = importlib.util.spec_from_file_location("cfg", path)
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not load config module from {config_path!r}."
            )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return dict(mod.config), getattr(mod, "algorithm_entry", None)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous_dont_write_bytecode
        for name in isolated_modules:
            sys.modules.pop(name, None)
        sys.modules.update(previous_modules)


def _load_raw_config(config_path: str) -> dict[str, Any]:
    """Load only the serializable config mapping for tooling and sweeps."""
    raw_config, _ = _load_config_source(config_path)
    return raw_config


def _local_source_module_names(local_source: Path) -> tuple[str, ...]:
    """Return captured module names from parents to children for isolation."""
    names: set[str] = set()
    for path in local_source.rglob("*.py"):
        relative = path.relative_to(local_source)
        parts = relative.parts[:-1]
        if path.name != "__init__.py":
            parts = (*parts, path.stem)
        for length in range(1, len(parts) + 1):
            names.add(".".join(parts[:length]))
    return tuple(sorted(names, key=lambda name: (name.count("."), name)))


def _populate_dataclass(
    config_cls: type[ConfigT],
    raw_config: dict[str, Any],
    *,
    source_path: str | None = None,
    algorithm_entry: Any | None = None,
) -> ConfigT:
    field_names = {
        field.name
        for field in fields(config_cls)
        if field.init and field.metadata.get("artifact", True)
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
    entry = resolve_algorithm_entry(
        raw_config.get("algorithm"), algorithm_entry
    )
    if not issubclass(entry.config_type, BaseTrainingConfig):
        raise TypeError(
            "AlgorithmEntry.config_type must inherit BaseTrainingConfig."
        )
    if config_cls is not entry.config_type:
        raise TypeError(
            "Config loader selected a different AlgorithmEntry.config_type: "
            f"{config_cls.__name__} != {entry.config_type.__name__}."
        )
    constraint_regime = entry.capabilities.constraint_regime
    if "constraint_regime" in raw_config:
        raise ValueError(
            "config.constraint_regime is derived from config.algorithm; remove "
            "it from the config file."
        )
    if constraint_regime not in (None, "soft", "hard"):
        raise ValueError(
            f"algorithm {entry.name!r} declares invalid constraint_regime="
            f"{constraint_regime!r}."
        )
    values = deepcopy(raw_config)
    values["constraint_regime"] = constraint_regime
    agent_configs = values.get("agent_configs")
    if agent_configs is None:
        raise ValueError("config.agent_configs must be provided in the config file.")
    if not isinstance(agent_configs, list) or not agent_configs:
        raise ValueError("config.agent_configs must be a non-empty list.")
    values["num_agents"] = len(agent_configs)
    config = config_cls(
        **values,
        source_path=source_path,
        algorithm_entry=algorithm_entry,
    )

    require_environment_class(config)

    if type(config.num_parallel_envs) is not int or config.num_parallel_envs < 1:
        if config.num_parallel_envs == 0:
            raise ValueError("config.num_parallel_envs must be set by the user.")
        raise ValueError("config.num_parallel_envs must be a positive integer.")

    if not isinstance(config.env_kwargs, dict):
        raise TypeError("config.env_kwargs must be a dict.")
    horizon_overrides = sorted({"hours", "dt"}.intersection(config.env_kwargs))
    if horizon_overrides:
        raise ValueError(
            "config hours and dt are top-level fields; remove these duplicate "
            f"env_kwargs entries: {horizon_overrides}."
        )
    if (
        entry.capabilities.requires_full_episode_updates
        and config.num_envstep_per_update != config.episode_length
    ):
        raise ValueError(
            f"Algorithm {config.algorithm!r} requires "
            "num_envstep_per_update == episode_length: each update fresh-resets "
            "its scenario, and published training metrics represent complete "
            "episodes."
        )

    require_data_subpath(config.data_path)
    if not isinstance(config.profile_data, dict) or not config.profile_data:
        raise ValueError(
            "config.profile_data must explicitly define profile assignments."
        )
    expected_profile_keys = {"assignment", "assignment_seed"}
    if set(config.profile_data) != expected_profile_keys:
        missing = sorted(expected_profile_keys - set(config.profile_data))
        unknown = sorted(set(config.profile_data) - expected_profile_keys)
        raise ValueError(
            "config.profile_data contains assignments only; "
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

    for name in (
        "seed",
        "split_seed",
        "evaluation_seed",
    ):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"config.{name} must be a non-negative integer.")
    for name in (
        "chunk_updates",
        "checkpoint_every_chunks",
        "validation_every_chunks",
    ):
        value = getattr(config, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"config.{name} must be a positive integer.")
    if type(config.debug_per_update) is not bool:
        raise TypeError("config.debug_per_update must be bool.")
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
        if config.validation_prop <= 0.0:
            raise ValueError(
                "config.selection_strategy='validation' requires "
                "config.validation_prop > 0."
            )
        if not config.validation_seeds:
            raise ValueError(
                "config.selection_strategy='validation' requires at least one "
                "config.validation_seeds entry."
            )
    elif config.validation_prop != 0.0:
        raise ValueError(
            "config.selection_strategy='final' requires config.validation_prop=0."
        )
    elif config.validation_seeds:
        raise ValueError(
            "config.selection_strategy='final' requires empty "
            "config.validation_seeds."
        )
    if constraint_regime is not None:
        if config.constraint_regime != constraint_regime:
            raise ValueError(
                f"algorithm {config.algorithm!r} requires constraint_regime="
                f"{constraint_regime!r}."
            )
        if config.constraint_regime == "soft":
            if config.feasibility_tolerance is not None:
                raise ValueError(
                    "Soft-constrained RL does not use feasibility_tolerance."
                )
        else:
            if config.constraint_coeffs:
                raise ValueError(
                    "Hard-constrained RL does not use constraint_coeffs."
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
    elif config.constraint_regime is not None or config.feasibility_tolerance is not None:
        raise ValueError(
            f"algorithm {config.algorithm!r} does not use an RL constraint regime."
        )
    if not isinstance(config.run_root, str) or not config.run_root:
        raise ValueError("config.run_root must be a non-empty string.")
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

    return config


def load_config(config_path: str) -> Any:
    source_path = str(Path(config_path).resolve())
    raw_config, project_entry = _load_config_source(source_path)
    entry = resolve_algorithm_entry(raw_config.get("algorithm"), project_entry)
    return _populate_dataclass(
        entry.config_type,
        raw_config,
        source_path=source_path,
        algorithm_entry=project_entry,
    )
