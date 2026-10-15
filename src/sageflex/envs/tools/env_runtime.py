"""Read profile steps and assemble public environment time steps and specs."""

from __future__ import annotations

from typing import Any

import chex
from flax.core import FrozenDict, freeze
import jax
import jax.numpy as jnp

from ...data.profile_schema import ResolvedProfilePlan
from .transition import CoreTransition
from ..types import (
    AgentStepMetrics,
    ArraySpec,
    ConstraintValues,
    EnvState,
    EpisodeStep,
    ProfileValues,
    TimeStep,
    array_spec,
    tree_specs,
)


from . import env_validation


def gather_profile_values(
    episode_step: EpisodeStep,
    profile_plan: ResolvedProfilePlan,
) -> ProfileValues:
    """Gather compact source rows into exact-size immutable profile leaves.

    Input leaves are ``float32 (P_group,)``. Output leaves are
    ``float32 (N_target,)`` in the target order fixed by ``profile_plan``.
    No signal is expanded to the global physical-device axis ``(D,)``.
    """
    expected_groups = {group.group for group in profile_plan.groups}
    if set(episode_step) != expected_groups:
        raise ValueError(
            "EpisodeStep profile groups must match the resolved plan exactly; "
            f"expected {tuple(sorted(expected_groups))}, received "
            f"{tuple(sorted(episode_step))}."
        )
    groups: dict[str, FrozenDict[str, chex.Array]] = {}
    for group in profile_plan.groups:
        group_values = episode_step[group.group]
        expected_signals = set(group.signal_names)
        if set(group_values) != expected_signals:
            raise ValueError(
                f"EpisodeStep group {group.group!r} signals must match the "
                f"resolved schema exactly; expected "
                f"{tuple(sorted(expected_signals))}, received "
                f"{tuple(sorted(group_values))}."
            )
        source_rows = jnp.asarray(group.source_rows, dtype=jnp.int32)
        scales = jnp.asarray(group.scales, dtype=jnp.float32)
        expected_source_shape = (len(group.source_ids),)
        signal_values: dict[str, chex.Array] = {}
        for signal_name in group.signal_names:
            raw_values = group_values[signal_name]
            dtype = getattr(raw_values, "dtype", None)
            shape = getattr(raw_values, "shape", None)
            if dtype != jnp.float32 or shape != expected_source_shape:
                raise ValueError(
                    f"{group.group}.{signal_name} must be float32 with shape "
                    f"{expected_source_shape}; received {dtype} {shape}."
                )
            source_values = jnp.asarray(raw_values)
            signal_values[signal_name] = (source_values[source_rows] * scales).astype(
                jnp.float32
            )
        groups[group.group] = freeze(signal_values)
    return freeze(groups)


def network_device_indices(env) -> chex.Array:
    """Expand the network's int32 ``(A,)`` meter map to device order."""
    meter_to_bus = env.network.meter_to_bus
    dtype, shape = env_validation.array_metadata(
        meter_to_bus, "NetworkBlock.meter_to_bus"
    )
    if dtype != jnp.int32 or shape != (env.num_agents,):
        raise ValueError(
            "NetworkBlock.meter_to_bus must be int32 with shape "
            f"{(env.num_agents,)}, got {dtype} {shape}."
        )
    return meter_to_bus[env.device_to_agent]


def build_agent_obs(
    env,
    controllable_obs: chex.Array,
) -> tuple[chex.Array, ...]:
    """Group float32 ``(C, F)`` rows into one flat vector per agent."""
    observations: list[chex.Array] = []
    start = 0
    for device_count in env.agent_controllable_device_counts:
        end = start + device_count
        observations.append(jnp.reshape(controllable_obs[start:end], (-1,)))
        start = end
    return tuple(observations)


def agent_constraint_infos(
    env,
    metrics: AgentStepMetrics,
) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    """Build trainer keys directly from the static constraint catalog."""
    normalised = {
        constraint.name: metrics.normalised_constraints[:, constraint_index]
        for constraint_index, constraint in enumerate(env.agent_constraint_specs)
    }
    original = {
        constraint.raw_name: metrics.raw_constraints[:, constraint_index]
        for constraint_index, constraint in enumerate(env.agent_constraint_specs)
    }
    return normalised, original


def agent_margin_infos(
    env,
    metrics: AgentStepMetrics,
) -> tuple[
    dict[str, jnp.ndarray],
    dict[str, jnp.ndarray],
    dict[str, jnp.ndarray],
]:
    """Expose owner-wise margins and their static applicability mask."""
    normalised = {
        constraint.name: metrics.normalised_constraint_margins[:, constraint_index]
        for constraint_index, constraint in enumerate(env.agent_constraint_specs)
    }
    original = {
        constraint.raw_name: metrics.raw_constraint_margins[:, constraint_index]
        for constraint_index, constraint in enumerate(env.agent_constraint_specs)
    }
    applicability = {
        constraint.name: metrics.constraint_applicability[:, constraint_index]
        for constraint_index, constraint in enumerate(env.agent_constraint_specs)
    }
    return normalised, original, applicability


def zero_constraint_values(env) -> ConstraintValues:
    """Return reset-time zeros with the configured static constraint tree."""
    agent_zeros = jnp.zeros((env.num_agents,), dtype=jnp.float32)
    scalar_zero = jnp.asarray(0.0, dtype=jnp.float32)
    agent_false = jnp.zeros((env.num_agents,), dtype=jnp.bool_)
    scalar_false = jnp.asarray(False, dtype=jnp.bool_)
    normalised_agent = {name: agent_zeros for name in env.agent_constraint_names}
    raw_agent = {
        constraint.raw_name: agent_zeros for constraint in env.agent_constraint_specs
    }
    normalised_global = {name: scalar_zero for name in env.global_constraint_names}
    raw_global = {
        raw_name: scalar_zero for raw_name in env.global_constraint_raw_names.values()
    }
    return ConstraintValues(
        normalised_agent_violations=normalised_agent,
        raw_agent_violations=raw_agent,
        normalised_global_violations=normalised_global,
        raw_global_violations=raw_global,
        normalised_agent_margins=normalised_agent,
        raw_agent_margins=raw_agent,
        normalised_global_margins=normalised_global,
        raw_global_margins=raw_global,
        agent_applicability={name: agent_false for name in env.agent_constraint_names},
        global_applicability={
            name: scalar_false for name in env.global_constraint_names
        },
    )


def finalize_transition(
    env,
    previous_state: EnvState,
    transition: CoreTransition,
) -> CoreTransition:
    """Validate researcher output, then apply core-owned time progression."""
    env_validation.validate_researcher_transition(env, previous_state, transition)
    env_validation.require_int32_shape(previous_state.t, "state.t", ())
    next_t = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
    # Time is an environment-boundary value, not a custom logic output.
    transition = transition._replace(next_state=transition.next_state.replace(t=next_t))
    return transition


def time_step_from_transition(
    env,
    previous_state: EnvState,
    transition: CoreTransition,
) -> TimeStep:
    """Apply the fixed episode boundary to one validated logic result."""
    completed_actions = previous_state.t + jnp.asarray(1, dtype=jnp.int32)
    truncated = jnp.asarray(completed_actions >= env.episode_length, dtype=jnp.bool_)
    ended = jnp.logical_or(transition.terminated, truncated)
    time_step = TimeStep(
        observations=transition.observations,
        global_observation=env_validation.validated_global_observation(
            env, transition.next_state, transition.observations
        ),
        rewards=transition.rewards,
        first=jnp.asarray(False, dtype=jnp.bool_),
        terminated=transition.terminated,
        truncated=truncated,
        discount=jnp.where(ended, 0.0, 1.0).astype(jnp.float32),
        costs=transition.costs,
        constraints=transition.constraints,
    )
    return time_step


def default_init_state_arrays(
    env,
    use_random_perturbation: bool = True,
    key: chex.PRNGKey | None = None,
) -> tuple[jnp.ndarray, ...]:
    """Return one float32 ``(D,)`` initial array per physical state field.

    Device initial_state_bounds() supplies initial, lower, upper and
    perturbation_scale. Construction stores the scaled span
    (upper - lower) * perturbation_scale. Reset returns
    clip(initial + Uniform(-0.5, 0.8) * scaled_span, lower, upper).
    Keys split in physical_state_fields order. This sampling rule belongs
    to reset, not to the learner's exploration policy.
    """
    if key is None:
        key = jax.random.PRNGKey(env.network_seed)
    keys = jax.random.split(key, len(env.physical_state_fields))
    values: list[jnp.ndarray] = []
    for field, field_key in zip(env.physical_state_fields, keys):
        initial = env.initial_state_values[field]
        if use_random_perturbation:
            random_offset = jax.random.uniform(
                field_key,
                shape=(env.num_devices,),
                minval=-0.5,
                maxval=0.8,
                dtype=jnp.float32,
            )
            initial = initial + (random_offset * env.state_perturbation_spans[field])
            initial = jnp.clip(
                initial,
                env.state_lower_bounds[field],
                env.state_upper_bounds[field],
            )
        values.append(jnp.asarray(initial, dtype=jnp.float32))
    return tuple(values)


def protocol_episode_step(env) -> EpisodeStep:
    """Build a finite shape-only reset input without reading episode data."""
    return {
        group.group: {
            signal_name: jnp.zeros(
                (len(group.source_ids),),
                dtype=jnp.float32,
            )
            for signal_name in group.signal_names
        }
        for group in env.episode_provider.profile_plan.groups
    }


def get_protocol_specs(
    env,
) -> tuple[dict[str, ArraySpec], Any, TimeStep]:
    """Derive reset-output specs eagerly, without provider I/O or JIT."""
    if env._protocol_specs is None:
        initial_state = default_init_state_arrays(env, use_random_perturbation=False)
        state, time_step = env.reset_env(
            jax.random.PRNGKey(0),
            protocol_episode_step(env),
            initial_state,
        )
        observation_specs = {
            agent: array_spec(time_step.observations[agent]) for agent in env.agents
        }
        env._protocol_specs = (
            observation_specs,
            tree_specs(state),
            tree_specs(time_step),
        )
    return env._protocol_specs
