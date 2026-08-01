"""Strict, dependency-light contracts for reusable benchmark result files."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


SAGEFLEX_DATA_PIPELINE = "agent_meter_grain_v2"
SAGEFLEX_TIMING_CONTRACT = "process_wall_plus_jit_train_v2"
BENCHMARK_CONFIG_CONTRACT = "matched_ippo_hyperparameters_v1"
EPYMARL_DATA_PIPELINE = (
    "example_device_data_v0.2_shared_profile_0_"
    "split42_peaks4_3_v1"
)
MATCHED_DISTNET_RETURN_METRICS = frozenset(
    {
        "cost",
        "vio_network_failure",
        "vio_soc_end",
        "vio_soc_step",
        "vio_voltage",
    }
)


def _require_fields(
    result: Mapping[str, Any],
    fields: set[str],
    framework: str,
) -> None:
    missing = sorted(fields - set(result))
    if missing:
        raise ValueError(f"{framework} result is missing fields: {missing}")


def _scalar_text(result: Mapping[str, Any], key: str) -> str:
    values = np.asarray(result[key])
    if values.size != 1:
        raise ValueError(f"Result field {key!r} must contain one value.")
    return str(values.flat[0])


def _scalar_float(result: Mapping[str, Any], key: str) -> float:
    values = np.asarray(result[key])
    if values.size != 1:
        raise ValueError(f"Result field {key!r} must contain one value.")
    value = float(values.flat[0])
    if not np.isfinite(value):
        raise ValueError(f"Result field {key!r} must be finite.")
    return value


def _exact_integer(
    result: Mapping[str, Any],
    key: str,
    expected: int,
    framework: str,
) -> None:
    value = _scalar_float(result, key)
    if not value.is_integer() or int(value) != int(expected):
        raise ValueError(
            f"{framework} result {key} must be {expected}, got {value}."
        )


def _finite_history(
    result: Mapping[str, Any],
    key: str,
    length: int,
    framework: str,
) -> np.ndarray:
    values = np.asarray(result[key])
    if values.shape != (length,) or not np.issubdtype(
        values.dtype, np.number
    ) or not np.isfinite(values).all():
        raise ValueError(
            f"{framework} {key} must contain {length} finite numeric values."
        )
    return values


def validate_matched_distnet_return_metrics(
    result: Mapping[str, Any],
    *,
    n_updates: int,
) -> None:
    """Require every metric needed for the matched IEEE13 team return."""
    _require_fields(result, {"metric_names"}, "SAGEflex")
    metric_values = np.asarray(result["metric_names"])
    if metric_values.ndim != 1:
        raise ValueError("SAGEflex metric_names must be a vector.")
    metric_names = {
        str(name) for name in metric_values.tolist()
    }
    missing = sorted(MATCHED_DISTNET_RETURN_METRICS - metric_names)
    if missing:
        raise ValueError(
            "SAGEflex result cannot reconstruct the matched DistNet return; "
            f"missing metrics: {missing}"
        )
    _require_fields(result, set(MATCHED_DISTNET_RETURN_METRICS), "SAGEflex")
    for metric_name in MATCHED_DISTNET_RETURN_METRICS:
        _finite_history(result, metric_name, n_updates, "SAGEflex")
    if np.any(np.asarray(result["vio_network_failure"]) != 0.0):
        raise ValueError(
            "SAGEflex return reconstruction requires zero network failures."
        )


def _validate_common_completed(
    result: Mapping[str, Any],
    *,
    framework: str,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    ppo_epochs: int,
    data_pipeline: str,
    config_contract: str,
    seed: int,
    hidden_dim: int,
) -> float:
    _require_fields(
        result,
        {
            "status",
            "total_time",
            "n_updates",
            "n_agents",
            "n_envs",
            "n_steps",
            "ppo_epochs",
            "env_steps_per_update",
            "data_pipeline",
            "config_contract",
            "seed",
            "hidden_dim",
        },
        framework,
    )
    if _scalar_text(result, "status") != "completed":
        raise ValueError(f"{framework} result status must be 'completed'.")
    if _scalar_text(result, "data_pipeline") != data_pipeline:
        raise ValueError(f"{framework} data pipeline is stale or missing.")
    if _scalar_text(result, "config_contract") != config_contract:
        raise ValueError(f"{framework} benchmark config contract is stale.")
    for key, expected in (
        ("n_agents", n_agents),
        ("n_updates", n_updates),
        ("n_envs", n_envs),
        ("n_steps", n_steps),
        ("ppo_epochs", ppo_epochs),
        ("env_steps_per_update", n_envs * n_steps),
        ("seed", seed),
        ("hidden_dim", hidden_dim),
    ):
        _exact_integer(result, key, expected, framework)
    total_time = _scalar_float(result, "total_time")
    if total_time <= 0.0:
        raise ValueError(f"{framework} total_time must be positive.")
    return total_time


def validate_completed_epymarl_result(
    result: Mapping[str, Any],
    *,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    ppo_epochs: int,
    data_pipeline: str,
    epymarl_config: str,
    q_nstep: int,
    fleet_contract: str,
    return_contract: str,
    config_contract: str,
    seed: int,
    hidden_dim: int,
) -> None:
    """Require one complete EPyMARL record at the declared logging cadence."""
    _validate_common_completed(
        result,
        framework="EPyMARL",
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=n_envs,
        n_steps=n_steps,
        ppo_epochs=ppo_epochs,
        data_pipeline=data_pipeline,
        config_contract=config_contract,
        seed=seed,
        hidden_dim=hidden_dim,
    )
    _require_fields(
        result,
        {
            "return_mean",
            "return_mean_steps",
            "epymarl_config",
            "epymarl_q_nstep",
            "fleet_contract",
            "return_contract",
        },
        "EPyMARL",
    )
    if _scalar_text(result, "epymarl_config") != epymarl_config:
        raise ValueError(f"EPyMARL config must be {epymarl_config!r}.")
    _exact_integer(result, "epymarl_q_nstep", q_nstep, "EPyMARL")
    if _scalar_text(result, "fleet_contract") != fleet_contract:
        raise ValueError("EPyMARL fleet contract is stale or missing.")
    if _scalar_text(result, "return_contract") != return_contract:
        raise ValueError("EPyMARL return contract is stale or missing.")
    _finite_history(result, "return_mean", n_updates, "EPyMARL")
    steps = _finite_history(
        result,
        "return_mean_steps",
        n_updates,
        "EPyMARL",
    )
    expected_steps = np.arange(1, n_updates + 1, dtype=np.int64) * (
        n_envs * n_steps
    )
    if not np.array_equal(steps, expected_steps):
        raise ValueError(
            "EPyMARL return_mean_steps must record exactly one point per update."
        )


def validate_completed_sageflex_result(
    result: Mapping[str, Any],
    *,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    ppo_epochs: int,
    data_pipeline: str,
    timing_contract: str,
    fleet_contract: str,
    return_contract: str,
    config_contract: str,
    seed: int,
    hidden_dim: int,
) -> None:
    """Require complete learner metrics and process-level timing metadata."""
    total_time = _validate_common_completed(
        result,
        framework="SAGEflex",
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=n_envs,
        n_steps=n_steps,
        ppo_epochs=ppo_epochs,
        data_pipeline=data_pipeline,
        config_contract=config_contract,
        seed=seed,
        hidden_dim=hidden_dim,
    )
    _require_fields(
        result,
        {
            "metric_names",
            "jit_time",
            "train_only_time",
            "process_overhead_time",
            "timing_contract",
            "fleet_contract",
            "return_contract",
        },
        "SAGEflex",
    )
    if _scalar_text(result, "timing_contract") != timing_contract:
        raise ValueError("SAGEflex timing contract is stale or missing.")
    if _scalar_text(result, "fleet_contract") != fleet_contract:
        raise ValueError("SAGEflex fleet contract is stale or missing.")
    if _scalar_text(result, "return_contract") != return_contract:
        raise ValueError("SAGEflex return contract is stale or missing.")

    metric_values = np.asarray(result["metric_names"])
    if metric_values.ndim != 1 or metric_values.size == 0:
        raise ValueError("SAGEflex metric_names must be a non-empty vector.")
    metric_names = tuple(str(value) for value in metric_values.tolist())
    if len(metric_names) != len(set(metric_names)) or not {
        "cost",
        "actor_loss",
        "critic_loss",
        "entropy",
        "ratio",
    }.issubset(metric_names):
        raise ValueError("SAGEflex metric_names is incomplete or ambiguous.")
    _require_fields(result, set(metric_names), "SAGEflex")
    for metric_name in metric_names:
        _finite_history(result, metric_name, n_updates, "SAGEflex")

    jit_time = _scalar_float(result, "jit_time")
    train_time = _scalar_float(result, "train_only_time")
    overhead_time = _scalar_float(result, "process_overhead_time")
    if jit_time < 0.0 or train_time < 0.0 or overhead_time < 0.0:
        raise ValueError("SAGEflex timing components must be non-negative.")
    if not np.isclose(
        total_time,
        jit_time + train_time + overhead_time,
        rtol=1.0e-6,
        atol=1.0e-9,
    ):
        raise ValueError("SAGEflex process timing fields are inconsistent.")


def _validate_timeout_common(
    result: Mapping[str, Any],
    *,
    framework: str,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    ppo_epochs: int,
    data_pipeline: str,
    timeout_seconds: float,
    config_contract: str,
    seed: int,
    hidden_dim: int,
) -> tuple[float, float]:
    """Validate fields shared by both process-timeout result formats."""
    _require_fields(
        result,
        {
            "status",
            "total_time",
            "completed_env_steps",
            "completed_updates",
            "target_env_steps",
            "timeout_seconds",
            "n_updates",
            "n_agents",
            "n_envs",
            "n_steps",
            "ppo_epochs",
            "env_steps_per_update",
            "data_pipeline",
            "config_contract",
            "seed",
            "hidden_dim",
        },
        framework,
    )
    if _scalar_text(result, "status") != "timeout":
        raise ValueError(f"{framework} result status must be 'timeout'.")
    if _scalar_text(result, "data_pipeline") != data_pipeline:
        raise ValueError(f"{framework} data pipeline is stale or missing.")
    if _scalar_text(result, "config_contract") != config_contract:
        raise ValueError(f"{framework} benchmark config contract is stale.")
    for key, expected in (
        ("n_agents", n_agents),
        ("n_updates", n_updates),
        ("n_envs", n_envs),
        ("n_steps", n_steps),
        ("ppo_epochs", ppo_epochs),
        ("env_steps_per_update", n_envs * n_steps),
        ("target_env_steps", n_updates * n_envs * n_steps),
        ("seed", seed),
        ("hidden_dim", hidden_dim),
    ):
        _exact_integer(result, key, expected, framework)
    total_time = _scalar_float(result, "total_time")
    if total_time <= 0.0:
        raise ValueError(f"{framework} total_time must be positive.")
    if timeout_seconds <= 0.0:
        raise ValueError("timeout_seconds must be positive.")
    if not np.isclose(
        _scalar_float(result, "timeout_seconds"),
        float(timeout_seconds),
    ):
        raise ValueError(f"{framework} timeout_seconds does not match.")
    if total_time < float(timeout_seconds):
        raise ValueError(
            f"{framework} timeout result ended before its declared timeout."
        )

    completed_steps = _scalar_float(result, "completed_env_steps")
    target_steps = n_updates * n_envs * n_steps
    if (
        not completed_steps.is_integer()
        or completed_steps < 0.0
        or completed_steps >= target_steps
    ):
        raise ValueError(f"{framework} completed_env_steps is invalid.")
    completed_updates = _scalar_float(result, "completed_updates")
    if not np.isclose(
        completed_updates,
        completed_steps / float(n_envs * n_steps),
    ):
        raise ValueError(f"{framework} completed_updates is inconsistent.")
    return completed_steps, completed_updates


def validate_sageflex_timeout_result(
    result: Mapping[str, Any],
    *,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    ppo_epochs: int,
    data_pipeline: str,
    timeout_seconds: float,
    timing_contract: str,
    fleet_contract: str,
    return_contract: str,
    config_contract: str,
    seed: int,
    hidden_dim: int,
) -> None:
    """Require a reusable SAGEflex process timeout without false progress."""
    completed_steps, _ = _validate_timeout_common(
        result,
        framework="SAGEflex",
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=n_envs,
        n_steps=n_steps,
        ppo_epochs=ppo_epochs,
        data_pipeline=data_pipeline,
        timeout_seconds=timeout_seconds,
        config_contract=config_contract,
        seed=seed,
        hidden_dim=hidden_dim,
    )
    _require_fields(
        result,
        {"timing_contract", "fleet_contract", "return_contract"},
        "SAGEflex",
    )
    if _scalar_text(result, "timing_contract") != timing_contract:
        raise ValueError("SAGEflex timing contract is stale or missing.")
    if _scalar_text(result, "fleet_contract") != fleet_contract:
        raise ValueError("SAGEflex fleet contract is stale or missing.")
    if _scalar_text(result, "return_contract") != return_contract:
        raise ValueError("SAGEflex return contract is stale or missing.")
    if completed_steps != 0.0:
        raise ValueError(
            "SAGEflex timeout cannot claim progress without a saved result."
        )


def validate_epymarl_timeout_result(
    result: Mapping[str, Any],
    *,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    ppo_epochs: int,
    data_pipeline: str,
    timeout_seconds: float,
    epymarl_config: str,
    q_nstep: int,
    fleet_contract: str,
    return_contract: str,
    config_contract: str,
    seed: int,
    hidden_dim: int,
) -> None:
    """Require a reusable EPyMARL timeout at exact update boundaries."""
    _, completed_updates = _validate_timeout_common(
        result,
        framework="EPyMARL",
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=n_envs,
        n_steps=n_steps,
        ppo_epochs=ppo_epochs,
        data_pipeline=data_pipeline,
        timeout_seconds=timeout_seconds,
        config_contract=config_contract,
        seed=seed,
        hidden_dim=hidden_dim,
    )
    _require_fields(
        result,
        {
            "epymarl_config",
            "epymarl_q_nstep",
            "fleet_contract",
            "return_contract",
            "return_mean",
            "return_mean_steps",
        },
        "EPyMARL",
    )
    if _scalar_text(result, "epymarl_config") != epymarl_config:
        raise ValueError(f"EPyMARL config must be {epymarl_config!r}.")
    _exact_integer(result, "epymarl_q_nstep", q_nstep, "EPyMARL")
    if _scalar_text(result, "fleet_contract") != fleet_contract:
        raise ValueError("EPyMARL fleet contract is stale or missing.")
    if _scalar_text(result, "return_contract") != return_contract:
        raise ValueError("EPyMARL return contract is stale or missing.")
    if not completed_updates.is_integer():
        raise ValueError("EPyMARL timeout must contain whole completed updates.")

    completed_count = int(completed_updates)
    _finite_history(result, "return_mean", completed_count, "EPyMARL")
    return_steps = _finite_history(
        result,
        "return_mean_steps",
        completed_count,
        "EPyMARL",
    )
    expected_steps = np.arange(
        1,
        completed_count + 1,
        dtype=np.int64,
    ) * (n_envs * n_steps)
    if not np.array_equal(return_steps, expected_steps):
        raise ValueError(
            "EPyMARL timeout return history has an invalid update cadence."
        )
