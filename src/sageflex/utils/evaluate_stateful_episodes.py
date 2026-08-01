"""Evaluate held-out episodes with explicit reset or chronological semantics."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from sageflex.algorithms.util import episode_next_time_indices, slice_episode_step
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.networks.distribution import DistributionBackend
from sageflex.envs.networks.transmission_distribution import (
    TransmissionDistributionBackend,
)
from sageflex.envs.types import TimeStep


def _stack_agent_dict(
    values: dict[str, Any],
    agent_names: tuple[str, ...],
) -> jnp.ndarray:
    return jnp.stack(
        [jnp.asarray(values[agent], dtype=jnp.float32) for agent in agent_names],
        axis=0,
    )


ActionFn = Callable[
    [TimeStep, Any, jnp.ndarray],
    tuple[dict[str, jnp.ndarray], jnp.ndarray],
]


def _distribution_voltage_limits(env: DistNetEnv) -> tuple[float, float]:
    """Return feeder limits, or NaNs for an environment without a feeder."""
    backend = env.network_backend
    if isinstance(backend, TransmissionDistributionBackend):
        backend = backend.distribution
    if not isinstance(backend, DistributionBackend):
        return np.nan, np.nan
    return float(backend.network.v_min), float(backend.network.v_max)


def _event_frequency(violation_events: int, applicable_events: int) -> float:
    """Return an event frequency, or zero when the event is never applicable."""
    if applicable_events == 0:
        return 0.0
    return float(violation_events / applicable_events)


def _applicable_episode_magnitude(
    episode_values: np.ndarray,
    applicable_event_counts: np.ndarray,
) -> float:
    """Average cumulative magnitude only over episodes where a KPI applies."""
    applicable_episodes = applicable_event_counts > 0
    if not np.any(applicable_episodes):
        return 0.0
    return float(np.mean(episode_values[applicable_episodes]))


def run_independent_evaluation(
    env: DistNetEnv,
    action_fn: ActionFn,
    key: jnp.ndarray,
    num_days: int = 30,
    start_day: int = 0,
    init_state_arrays: tuple[jnp.ndarray, ...] | None = None,
    save_prefix: str | None = None,
    violation_eps: float = 1e-8,
) -> dict[str, Any]:
    """Evaluate held-out episodes, resetting physical state before each episode."""
    return _run_evaluation(
        env=env,
        action_fn=action_fn,
        key=key,
        num_days=num_days,
        start_day=start_day,
        init_state_arrays=init_state_arrays,
        save_prefix=save_prefix,
        violation_eps=violation_eps,
        carry_physical_state=False,
    )


def run_chronological_carry_evaluation(
    env: DistNetEnv,
    action_fn: ActionFn,
    key: jnp.ndarray,
    num_days: int = 30,
    start_day: int = 0,
    init_state_arrays: tuple[jnp.ndarray, ...] | None = None,
    save_prefix: str | None = None,
    violation_eps: float = 1e-8,
) -> dict[str, Any]:
    """Carry physical state across strictly consecutive source episodes."""
    return _run_evaluation(
        env=env,
        action_fn=action_fn,
        key=key,
        num_days=num_days,
        start_day=start_day,
        init_state_arrays=init_state_arrays,
        save_prefix=save_prefix,
        violation_eps=violation_eps,
        carry_physical_state=True,
    )


def _run_evaluation(
    env: DistNetEnv,
    action_fn: ActionFn,
    key: jnp.ndarray,
    num_days: int,
    start_day: int,
    init_state_arrays: tuple[jnp.ndarray, ...] | None,
    save_prefix: str | None,
    violation_eps: float,
    carry_physical_state: bool,
) -> dict[str, Any]:
    """Run the shared compiled evaluator after validating episode selection.

    Args:
        env: DistNetEnv in test mode.
        action_fn: callable(time_step, state, key) -> (actions_dict, next_key)
        key: JAX PRNG key.
        num_days: number of split episodes to evaluate.
        start_day: day index inside env test split.
        init_state_arrays: optional arrays in ``env.physical_state_fields`` order.
        save_prefix: output path prefix, e.g. "results/eval_xxx".
        violation_eps: threshold for counting a violation event.
        carry_physical_state: whether final physical state initializes the next
            selected episode. Callers must use the public entry points above.
    """
    if type(num_days) is not int or num_days <= 0:
        raise ValueError(f"num_days must be a positive integer, got {num_days!r}.")
    if type(start_day) is not int or start_day < 0:
        raise ValueError(
            f"start_day must be a non-negative integer, got {start_day!r}."
        )

    provider_split = "test" if env.mode == "test" else "train"
    split_episode_ids = env.episode_provider.get_split_episode_ids(provider_split)
    effective_days = len(split_episode_ids)
    if effective_days <= 0:
        raise ValueError("Environment has empty dataset slice for this mode.")

    end_day = start_day + num_days
    if end_day > effective_days:
        raise ValueError(
            f"Requested split episodes [{start_day}, {end_day}), but the "
            f"{provider_split} split contains {effective_days} episodes."
        )

    day_indices = tuple(range(start_day, end_day))
    source_episode_ids = split_episode_ids[start_day:end_day]
    if carry_physical_state and any(
        next_id != source_id + 1
        for source_id, next_id in zip(
            source_episode_ids[:-1],
            source_episode_ids[1:],
            strict=True,
        )
    ):
        raise ValueError(
            "Chronological carry requires source episode IDs to be consecutive "
            f"and strictly increasing; selected IDs are {source_episode_ids}."
        )

    day_episodes = [
        env.episode_provider.get_episode(day_index, split=provider_split)
        for day_index in day_indices
    ]
    # Every float32 leaf has shape (E, P_group, T), where E is num_days.
    episode_batch = jax.tree.map(
        lambda *values: jnp.stack(values, axis=0),
        *day_episodes,
    )

    if init_state_arrays is None:
        day_init_state = env._default_init_state_arrays(perturb=False)
    else:
        day_init_state = init_state_arrays
    day_init_state = env._validate_initial_state_arrays(
        tuple(jax.device_get(day_init_state))
    )
    agent_names = tuple(env.agents)
    num_agents = int(env.num_agents)
    episode_length = int(env.episode_length)
    global_constraint_names = tuple(env.global_constraint_names)
    global_constraint_original_names = env.global_constraint_original_names
    missing_global_mappings = tuple(
        name
        for name in global_constraint_names
        if name not in global_constraint_original_names
    )
    if missing_global_mappings:
        raise ValueError(
            "Every global constraint requires an explicit raw-name mapping; "
            f"missing mappings for {missing_global_mappings}."
        )
    global_original_keys = tuple(
        str(global_constraint_original_names[name])
        for name in global_constraint_names
    )
    terminal_constraints_by_name = {
        constraint.name: constraint
        for spec in env.device_specs
        if env.device_type_counts[spec.type_name] > 0
        for constraint in spec.constraints
        if constraint.terminal
    }
    terminal_constraints = tuple(terminal_constraints_by_name.values())
    terminal_constraint_names = tuple(
        constraint.name for constraint in terminal_constraints
    )
    primary_global_constraint_name = (
        str(global_constraint_names[0]) if global_constraint_names else ""
    )
    primary_global_original_key = (
        str(global_original_keys[0]) if global_original_keys else ""
    )

    def _run_eval(eval_key, init_state, episodes):
        def _run_day(carry, episode_data):
            day_key, day_init_state = carry
            day_key, reset_key = jax.random.split(day_key)
            initial_step = slice_episode_step(episode_data, 0)
            state, time_step = env._reset_impl(
                reset_key,
                episode_step=initial_step,
                init_state_arrays=day_init_state,
            )

            def _step(step_carry, next_time_index):
                curr_state, curr_time_step, active, step_key = step_carry
                # Keep terminal state/TimeStep for diagnostics, but never feed
                # their potentially non-finite arrays to an inactive policy.
                policy_time_step = curr_time_step.replace(
                    observations=jax.tree.map(
                        lambda values: jnp.where(
                            active, values, jnp.zeros_like(values)
                        ),
                        curr_time_step.observations,
                    ),
                    global_observation=jnp.where(
                        active,
                        curr_time_step.global_observation,
                        jnp.zeros_like(curr_time_step.global_observation),
                    ),
                )
                policy_state = jax.tree.map(
                    lambda values: (
                        jnp.where(active, values, jnp.zeros_like(values))
                        if hasattr(values, "dtype")
                        else values
                    ),
                    curr_state,
                )
                actions_dict, step_key = action_fn(
                    policy_time_step,
                    policy_state,
                    step_key,
                )
                raw_action_batch = _stack_agent_dict(
                    actions_dict, agent_names
                ).reshape((num_agents, -1))

                step_key, env_step_key = jax.random.split(step_key)
                next_episode_step = slice_episode_step(
                    episode_data,
                    next_time_index,
                )
                candidate_state, candidate_step, telemetry = env.step_with_telemetry(
                    env_step_key, curr_state, actions_dict, next_episode_step
                )
                next_state = jax.tree.map(
                    lambda new, old: jnp.where(active, new, old),
                    candidate_state,
                    curr_state,
                )
                next_time_step = jax.tree.map(
                    lambda new, old: jnp.where(active, new, old),
                    candidate_step,
                    curr_time_step,
                )

                # Violations are float32 (C_g,) and float32 (C_t,).
                global_step_vio = (
                    jnp.stack(
                        [
                            jnp.where(
                                candidate_step.constraints.global_applicability[
                                    normalised_name
                                ],
                                candidate_step.constraints.raw_global_violations[
                                    raw_name
                                ],
                                jnp.zeros_like(
                                    candidate_step.constraints.raw_global_violations[
                                        raw_name
                                    ]
                                ),
                            )
                            for normalised_name, raw_name in zip(
                                global_constraint_names,
                                global_original_keys,
                                strict=True,
                            )
                        ]
                    )
                    if global_original_keys
                    else jnp.zeros((0,), dtype=jnp.float32)
                )
                terminal_step_vio = (
                    jnp.stack(
                        [
                            jnp.sum(
                                jnp.where(
                                    candidate_step.constraints.agent_applicability[
                                        constraint.name
                                    ],
                                    candidate_step.constraints.raw_agent_violations[
                                        constraint.raw_name
                                    ],
                                    jnp.zeros_like(
                                        candidate_step.constraints.raw_agent_violations[
                                            constraint.raw_name
                                        ]
                                    ),
                                )
                            )
                            for constraint in terminal_constraints
                        ]
                    )
                    if terminal_constraints
                    else jnp.zeros((0,), dtype=jnp.float32)
                )
                # Applicability is bool (C_g,) for step events and bool (C_t,)
                # for horizon-terminal events. Task termination is not a
                # terminal-constraint event because built-in terminal values
                # are only evaluated at horizon truncation.
                global_step_applicable = (
                    jnp.stack(
                        [
                            candidate_step.constraints.global_applicability[
                                name
                            ]
                            for name in global_constraint_names
                        ]
                    )
                    if global_constraint_names
                    else jnp.zeros((0,), dtype=jnp.bool_)
                )
                ended = (
                    candidate_step.terminated | candidate_step.truncated
                )
                terminal_event_applicable = (
                    jnp.stack(
                        [
                            jnp.any(
                                candidate_step.constraints.agent_applicability[
                                    constraint.name
                                ]
                            )
                            for constraint in terminal_constraints
                        ]
                    )
                    if terminal_constraints
                    else jnp.zeros((0,), dtype=jnp.bool_)
                )
                global_step_vio = jnp.where(
                    active,
                    global_step_vio,
                    jnp.zeros_like(global_step_vio),
                )
                horizon_terminal_event = active & candidate_step.truncated
                terminal_step_vio = jnp.where(
                    horizon_terminal_event,
                    terminal_step_vio,
                    jnp.zeros_like(terminal_step_vio),
                )
                global_step_applicable = global_step_applicable & active
                terminal_event_applicable = (
                    terminal_event_applicable & horizon_terminal_event
                )

                step_cost = (
                    jnp.sum(candidate_step.costs.original_agent)
                    + candidate_step.costs.original_global_extra
                )

                step_out = {
                    "valid": active,
                    "raw_actions": jnp.where(
                        active,
                        raw_action_batch.astype(jnp.float32),
                        jnp.zeros_like(raw_action_batch, dtype=jnp.float32),
                    ),
                    "actual_power": jnp.where(
                        active,
                        telemetry["agent_action_power_kW"],
                        jnp.zeros_like(telemetry["agent_action_power_kW"]),
                    ),
                    "soc": jnp.asarray(next_state.soc, dtype=jnp.float32),
                    "indoor_temp": jnp.asarray(
                        next_state.indoor_temp, dtype=jnp.float32
                    ),
                    "gen_p_prev": jnp.asarray(
                        next_state.gen_p_prev, dtype=jnp.float32
                    ),
                    "demand": jnp.asarray(
                        telemetry["demand_kW"], dtype=jnp.float32
                    ),
                    "solar": jnp.asarray(
                        telemetry["solar_kW"], dtype=jnp.float32
                    ),
                    "p_imp": jnp.asarray(
                        telemetry["import_price_GBP_per_kWh"],
                        dtype=jnp.float32,
                    ),
                    "p_exp": jnp.asarray(
                        telemetry["export_price_GBP_per_kWh"],
                        dtype=jnp.float32,
                    ),
                    "substation_power": jnp.asarray(
                        next_state.substation_power, dtype=jnp.float32
                    ),
                    "v_min_A": jnp.asarray(next_state.v_min_A, dtype=jnp.float32),
                    "v_max_A": jnp.asarray(next_state.v_max_A, dtype=jnp.float32),
                    "v_min_B": jnp.asarray(next_state.v_min_B, dtype=jnp.float32),
                    "v_max_B": jnp.asarray(next_state.v_max_B, dtype=jnp.float32),
                    "v_min_C": jnp.asarray(next_state.v_min_C, dtype=jnp.float32),
                    "v_max_C": jnp.asarray(next_state.v_max_C, dtype=jnp.float32),
                    "step_cost": jnp.where(
                        active,
                        step_cost,
                        jnp.zeros_like(step_cost),
                    ),
                    "step_global_vio": global_step_vio,
                    "step_terminal_vio": terminal_step_vio,
                    "global_step_applicable": global_step_applicable,
                    "terminal_event_applicable": terminal_event_applicable,
                }
                next_active = active & ~ended
                return (
                    next_state,
                    next_time_step,
                    next_active,
                    step_key,
                ), step_out

            next_time_indices = episode_next_time_indices(
                num_steps=episode_length,
                episode_length=episode_length,
            )
            (final_state, _, _, day_key), traj = jax.lax.scan(
                _step,
                (
                    state,
                    time_step,
                    jnp.asarray(True, dtype=jnp.bool_),
                    day_key,
                ),
                next_time_indices,
            )

            # float32 (C_t,): summed terminal violations for this episode.
            day_terminal_vio = jnp.sum(traj["step_terminal_vio"], axis=0)
            day_out = {
                "valid_hist": traj["valid"],
                "raw_actions": traj["raw_actions"],
                "actual_power": traj["actual_power"],
                "aggregate_dispatch": jnp.sum(traj["actual_power"], axis=1),
                "end_soc": jnp.asarray(final_state.soc, dtype=jnp.float32),
                "end_indoor_temp": jnp.asarray(
                    final_state.indoor_temp, dtype=jnp.float32
                ),
                "end_gen_p": jnp.asarray(final_state.gen_p_prev, dtype=jnp.float32),
                "soc_hist": traj["soc"],
                "indoor_temp_hist": traj["indoor_temp"],
                "gen_p_hist": traj["gen_p_prev"],
                "demand_hist": traj["demand"],
                "solar_hist": traj["solar"],
                "p_imp_hist": traj["p_imp"],
                "p_exp_hist": traj["p_exp"],
                "substation_power_hist": traj["substation_power"],
                "v_min_A_hist": traj["v_min_A"],
                "v_max_A_hist": traj["v_max_A"],
                "v_min_B_hist": traj["v_min_B"],
                "v_max_B_hist": traj["v_max_B"],
                "v_min_C_hist": traj["v_min_C"],
                "v_max_C_hist": traj["v_max_C"],
                "daily_cost": jnp.sum(traj["step_cost"]),
                "daily_global_vio": jnp.sum(traj["step_global_vio"], axis=0),
                "daily_global_step_violation_count": jnp.sum(
                    traj["step_global_vio"] > violation_eps,
                    axis=0,
                    dtype=jnp.int32,
                ),
                # Applicable-event counts are int32 (C_g,) and (C_t,).
                "daily_global_applicable_event_count": jnp.sum(
                    traj["global_step_applicable"],
                    axis=0,
                    dtype=jnp.int32,
                ),
                "daily_terminal_vio": day_terminal_vio,
                "daily_terminal_applicable_event_count": jnp.sum(
                    traj["terminal_event_applicable"],
                    axis=0,
                    dtype=jnp.int32,
                ),
                "daily_end_total_vio": jnp.sum(day_terminal_vio),
                "valid_steps": jnp.sum(traj["valid"], dtype=jnp.int32),
            }
            if carry_physical_state:
                next_init_state = tuple(
                    jnp.asarray(getattr(final_state, field), dtype=jnp.float32)
                    for field in env.physical_state_fields
                )
            else:
                next_init_state = init_state
            return (day_key, next_init_state), day_out

        (_, _), eval_out = jax.lax.scan(
            _run_day,
            (eval_key, init_state),
            episodes,
        )
        return eval_out

    eval_out = jax.jit(_run_eval)(key, day_init_state, episode_batch)
    eval_out = jax.device_get(eval_out)

    raw_actions_arr = np.asarray(eval_out["raw_actions"], dtype=np.float32)
    actual_power_arr = np.asarray(eval_out["actual_power"], dtype=np.float32)
    aggregate_dispatch_arr = np.asarray(
        eval_out["aggregate_dispatch"], dtype=np.float32
    )
    end_soc_arr = np.asarray(eval_out["end_soc"], dtype=np.float32)
    end_indoor_temp_arr = np.asarray(eval_out["end_indoor_temp"], dtype=np.float32)
    end_gen_p_arr = np.asarray(eval_out["end_gen_p"], dtype=np.float32)
    soc_hist_arr = np.asarray(eval_out["soc_hist"], dtype=np.float32)
    indoor_temp_hist_arr = np.asarray(
        eval_out["indoor_temp_hist"], dtype=np.float32
    )
    gen_p_hist_arr = np.asarray(eval_out["gen_p_hist"], dtype=np.float32)
    demand_hist_arr = np.asarray(eval_out["demand_hist"], dtype=np.float32)
    solar_hist_arr = np.asarray(eval_out["solar_hist"], dtype=np.float32)
    p_imp_hist_arr = np.asarray(eval_out["p_imp_hist"], dtype=np.float32)
    p_exp_hist_arr = np.asarray(eval_out["p_exp_hist"], dtype=np.float32)
    profile_indices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for group_name in ("demand", "solar"):
        if group_name in env.episode_provider.profile_plan.group_names:
            group = env.episode_provider.profile_plan.group(group_name)
            profile_indices[group_name] = (
                np.asarray(group.target_indices, dtype=np.int32),
                np.asarray(group.owner_indices, dtype=np.int32),
            )
        else:
            empty = np.empty((0,), dtype=np.int32)
            profile_indices[group_name] = (empty, empty)
    substation_power_hist_arr = np.asarray(
        eval_out["substation_power_hist"], dtype=np.float32
    )
    v_min_A_hist_arr = np.asarray(eval_out["v_min_A_hist"], dtype=np.float32)
    v_max_A_hist_arr = np.asarray(eval_out["v_max_A_hist"], dtype=np.float32)
    v_min_B_hist_arr = np.asarray(eval_out["v_min_B_hist"], dtype=np.float32)
    v_max_B_hist_arr = np.asarray(eval_out["v_max_B_hist"], dtype=np.float32)
    v_min_C_hist_arr = np.asarray(eval_out["v_min_C_hist"], dtype=np.float32)
    v_max_C_hist_arr = np.asarray(eval_out["v_max_C_hist"], dtype=np.float32)

    daily_cost = np.asarray(eval_out["daily_cost"], dtype=np.float32)
    daily_global_vio = np.asarray(eval_out["daily_global_vio"], dtype=np.float32)
    daily_global_step_violation_count = np.asarray(
        eval_out["daily_global_step_violation_count"],
        dtype=np.int32,
    )
    # Applicable-event counts are int32 (E, C_g) and int32 (E, C_t).
    daily_global_applicable_event_count = np.asarray(
        eval_out["daily_global_applicable_event_count"],
        dtype=np.int32,
    )
    daily_terminal_vio = np.asarray(
        eval_out["daily_terminal_vio"], dtype=np.float32
    )
    daily_terminal_applicable_event_count = np.asarray(
        eval_out["daily_terminal_applicable_event_count"],
        dtype=np.int32,
    )
    daily_end_total_vio = np.asarray(
        eval_out["daily_end_total_vio"], dtype=np.float32
    )
    valid_hist_arr = np.asarray(eval_out["valid_hist"], dtype=np.bool_)
    valid_steps_arr = np.asarray(eval_out["valid_steps"], dtype=np.int32)

    # Daily scalar/vector leaves use shape (E,), with E equal to num_days.
    source_episode_ids_array = np.asarray(source_episode_ids, dtype=np.int32)
    daily_metrics = {
        "eval_day": np.arange(num_days, dtype=np.int32),
        "data_idx": np.asarray(day_indices, dtype=np.int32),
        "source_episode_id": source_episode_ids_array,
        "valid_steps": valid_steps_arr,
        "daily_cost": daily_cost,
        "daily_global_vio": np.sum(daily_global_vio, axis=1),
        "daily_global_step_violation_count": np.sum(
            daily_global_step_violation_count,
            axis=1,
            dtype=np.int32,
        ),
        "daily_global_applicable_event_count": np.sum(
            daily_global_applicable_event_count,
            axis=1,
            dtype=np.int32,
        ),
        "daily_terminal_applicable_event_count": np.sum(
            daily_terminal_applicable_event_count,
            axis=1,
            dtype=np.int32,
        ),
        "daily_end_total_vio": daily_end_total_vio,
    }
    for i, name in enumerate(global_constraint_names):
        daily_metrics[f"daily_{name}_vio"] = daily_global_vio[:, i]
        daily_metrics[f"daily_{name}_step_violation_count"] = (
            daily_global_step_violation_count[:, i]
        )
        daily_metrics[f"daily_{name}_step_applicable_event_count"] = (
            daily_global_applicable_event_count[:, i]
        )
    for i, name in enumerate(terminal_constraint_names):
        daily_metrics[f"daily_{name}_vio"] = daily_terminal_vio[:, i]
        daily_metrics[f"daily_{name}_terminal_applicable_event_count"] = (
            daily_terminal_applicable_event_count[:, i]
        )
    daily_metrics_df = pd.DataFrame(daily_metrics)

    total_global_step_viol = int(daily_global_step_violation_count.sum())
    total_global_applicable_events = int(
        daily_global_applicable_event_count.sum()
    )
    total_terminal_viol = int(np.sum(daily_terminal_vio > violation_eps))
    total_terminal_applicable_events = int(
        daily_terminal_applicable_event_count.sum()
    )

    # Magnitudes are cumulative per episode, averaged only across episodes in
    # which at least one corresponding physical event was valid/applicable.
    global_mag = _applicable_episode_magnitude(
        daily_metrics_df["daily_global_vio"].to_numpy(dtype=np.float32),
        daily_metrics_df[
            "daily_global_applicable_event_count"
        ].to_numpy(dtype=np.int32),
    )
    end_total_mag = _applicable_episode_magnitude(
        daily_metrics_df["daily_end_total_vio"].to_numpy(dtype=np.float32),
        daily_metrics_df[
            "daily_terminal_applicable_event_count"
        ].to_numpy(dtype=np.int32),
    )
    overall_applicable_events = (
        total_global_applicable_events + total_terminal_applicable_events
    )
    overall_violation_events = total_global_step_viol + total_terminal_viol

    summary_metrics = {
        "num_days": int(num_days),
        "episode_length": int(env.episode_length),
        "num_agents": int(env.num_agents),
        "start_day": int(start_day),
        "global_constraint_name": primary_global_constraint_name,
        "global_constraint_original_key": primary_global_original_key,
        "global_step_violation_frequency": _event_frequency(
            total_global_step_viol,
            total_global_applicable_events,
        ),
        "global_violation_magnitude": global_mag,
        "end_state_violation_frequency": _event_frequency(
            total_terminal_viol,
            total_terminal_applicable_events,
        ),
        "end_state_violation_magnitude": end_total_mag,
        "overall_violation_frequency": _event_frequency(
            overall_violation_events,
            overall_applicable_events,
        ),
        "total_cost": float(daily_metrics_df["daily_cost"].sum()),
        "mean_daily_cost": float(daily_metrics_df["daily_cost"].mean()),
    }
    for i, name in enumerate(global_constraint_names):
        summary_metrics[f"{name}_step_violation_frequency"] = _event_frequency(
            int(daily_global_step_violation_count[:, i].sum()),
            int(daily_global_applicable_event_count[:, i].sum()),
        )
        summary_metrics[f"{name}_violation_magnitude"] = (
            _applicable_episode_magnitude(
                daily_global_vio[:, i],
                daily_global_applicable_event_count[:, i],
            )
        )
    for i, name in enumerate(terminal_constraint_names):
        values = daily_terminal_vio[:, i]
        summary_metrics[f"{name}_violation_frequency"] = _event_frequency(
            int(np.sum(values > violation_eps)),
            int(daily_terminal_applicable_event_count[:, i].sum()),
        )
        summary_metrics[f"{name}_violation_magnitude"] = (
            _applicable_episode_magnitude(
                values,
                daily_terminal_applicable_event_count[:, i],
            )
        )

    output_files = {}
    if save_prefix:
        save_dir = os.path.dirname(save_prefix)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        daily_metrics_path = f"{save_prefix}_daily_metrics.csv"
        summary_path = f"{save_prefix}_summary.json"
        actions_path = f"{save_prefix}_actions_dispatch.npz"

        daily_metrics_df.to_csv(daily_metrics_path, index=False)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_metrics, f, indent=2)

        gen_p_min_list = np.full((env.num_agents,), np.nan, dtype=np.float32)
        gen_p_max_list = np.full((env.num_agents,), np.nan, dtype=np.float32)
        for agent_index, agent_types in enumerate(env.agent_device_types):
            for device_index, device_type in zip(
                env.agent_device_indices[agent_index],
                agent_types,
                strict=True,
            ):
                if device_type != "gen":
                    continue
                gen_obj = env.all_device_instances[device_index]
                gen_p_min_list[agent_index] = float(
                    np.asarray(jnp.asarray(gen_obj.p_min)).reshape(-1)[0]
                )
                gen_p_max_list[agent_index] = float(
                    np.asarray(jnp.asarray(gen_obj.p_max)).reshape(-1)[0]
                )
                break

        network_v_min, network_v_max = _distribution_voltage_limits(env)
        np.savez_compressed(
            actions_path,
            raw_actions=raw_actions_arr,
            actual_power=actual_power_arr,
            aggregate_dispatch=aggregate_dispatch_arr,
            day_data_indices=np.asarray(day_indices, dtype=np.int32),
            source_episode_ids=source_episode_ids_array,
            valid_hist=valid_hist_arr,
            valid_steps=valid_steps_arr,
            daily_cost=daily_metrics_df["daily_cost"].to_numpy(dtype=np.float32),
            daily_global_vio=daily_metrics_df["daily_global_vio"].to_numpy(
                dtype=np.float32
            ),
            daily_terminal_vio=daily_terminal_vio,
            daily_global_applicable_event_count=(
                daily_global_applicable_event_count
            ),
            daily_terminal_applicable_event_count=(
                daily_terminal_applicable_event_count
            ),
            daily_end_total_vio=daily_metrics_df[
                "daily_end_total_vio"
            ].to_numpy(dtype=np.float32),
            end_soc=end_soc_arr,
            end_indoor_temp=end_indoor_temp_arr,
            end_gen_p=end_gen_p_arr,
            soc_hist=soc_hist_arr,
            indoor_temp_hist=indoor_temp_hist_arr,
            gen_p_hist=gen_p_hist_arr,
            demand_hist=demand_hist_arr,
            solar_hist=solar_hist_arr,
            demand_device_indices=profile_indices["demand"][0],
            demand_owner_indices=profile_indices["demand"][1],
            solar_device_indices=profile_indices["solar"][0],
            solar_owner_indices=profile_indices["solar"][1],
            p_imp_hist=p_imp_hist_arr,
            p_exp_hist=p_exp_hist_arr,
            substation_power_hist=substation_power_hist_arr,
            v_min_A_hist=v_min_A_hist_arr,
            v_max_A_hist=v_max_A_hist_arr,
            v_min_B_hist=v_min_B_hist_arr,
            v_max_B_hist=v_max_B_hist_arr,
            v_min_C_hist=v_min_C_hist_arr,
            v_max_C_hist=v_max_C_hist_arr,
            agent_types=np.asarray(env.agent_types_list, dtype="<U64"),
            capacity_list=np.asarray(env.capacity_list, dtype=np.float32),
            max_power_list=np.asarray(env.max_power_list, dtype=np.float32),
            hp_setpoint_list=np.asarray(env.hp_setpoint_list, dtype=np.float32),
            hp_deadband_list=np.asarray(env.hp_deadband_list, dtype=np.float32),
            gen_p_min_list=gen_p_min_list,
            gen_p_max_list=gen_p_max_list,
            network_v_min=np.asarray(network_v_min, dtype=np.float32),
            network_v_max=np.asarray(network_v_max, dtype=np.float32),
            global_constraint_name=np.asarray(
                primary_global_constraint_name, dtype="<U32"
            ),
            global_constraint_names=np.asarray(
                global_constraint_names, dtype="<U64"
            ),
            global_constraint_original_keys=np.asarray(
                global_original_keys, dtype="<U64"
            ),
            terminal_constraint_names=np.asarray(
                terminal_constraint_names, dtype="<U64"
            ),
        )

        output_files = {
            "daily_metrics_csv": daily_metrics_path,
            "summary_json": summary_path,
            "actions_npz": actions_path,
        }

    return {
        "summary_metrics": summary_metrics,
        "daily_metrics_df": daily_metrics_df,
        "raw_actions": raw_actions_arr,
        "actual_power": actual_power_arr,
        "aggregate_dispatch": aggregate_dispatch_arr,
        "end_soc": end_soc_arr,
        "end_indoor_temp": end_indoor_temp_arr,
        "end_gen_p": end_gen_p_arr,
        "soc_hist": soc_hist_arr,
        "indoor_temp_hist": indoor_temp_hist_arr,
        "gen_p_hist": gen_p_hist_arr,
        "demand_hist": demand_hist_arr,
        "solar_hist": solar_hist_arr,
        "demand_device_indices": profile_indices["demand"][0],
        "demand_owner_indices": profile_indices["demand"][1],
        "solar_device_indices": profile_indices["solar"][0],
        "solar_owner_indices": profile_indices["solar"][1],
        "p_imp_hist": p_imp_hist_arr,
        "p_exp_hist": p_exp_hist_arr,
        "substation_power_hist": substation_power_hist_arr,
        "v_min_A_hist": v_min_A_hist_arr,
        "v_max_A_hist": v_max_A_hist_arr,
        "v_min_B_hist": v_min_B_hist_arr,
        "v_max_B_hist": v_max_B_hist_arr,
        "v_min_C_hist": v_min_C_hist_arr,
        "v_max_C_hist": v_max_C_hist_arr,
        "global_constraint_name": primary_global_constraint_name,
        "source_episode_ids": source_episode_ids_array,
        "valid_hist": valid_hist_arr,
        "valid_steps": valid_steps_arr,
        "daily_global_applicable_event_count": (
            daily_global_applicable_event_count
        ),
        "daily_terminal_applicable_event_count": (
            daily_terminal_applicable_event_count
        ),
        "evaluation_mode": (
            "chronological_carry" if carry_physical_state else "independent"
        ),
        "daily_terminal_vio": daily_terminal_vio,
        "terminal_constraint_names": terminal_constraint_names,
        "output_files": output_files,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split-episode evaluation utility. Use run_independent_evaluation(...) "
            "or run_chronological_carry_evaluation(...) from your training script."
        )
    )
    parser.add_argument(
        "--help-only", action="store_true", help="Print guidance and exit."
    )
    return parser


if __name__ == "__main__":
    _build_parser().parse_args()
    print(
        "This module is intended to be imported and called from training code.\n"
        "Use run_independent_evaluation(env, action_fn, key, ...) for the default "
        "held-out evaluation."
    )
