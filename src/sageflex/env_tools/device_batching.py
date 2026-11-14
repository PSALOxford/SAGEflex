"""Execute exact-size device batches and map agent actions to devices."""

from __future__ import annotations

from typing import Any
from dataclasses import dataclass

import chex
from flax.core import FrozenDict, freeze
import jax
import jax.numpy as jnp

from sageflex.devices.types import DeviceSpec
from sageflex.envs.types import DeviceOutput, EnvState, StepBuffers


@dataclass(frozen=True, slots=True, eq=False)
class DeviceBatchPlan:
    """One exact-size homogeneous batch expanded statically during JIT tracing."""

    spec: DeviceSpec
    batched_blocks: Any | None
    device_indices: jnp.ndarray  # int32 (N_batch,)
    control_positions: jnp.ndarray  # int32 (N_batch,) or empty for passive
    # int32 (N_batch, action_dim), or (N_batch, 0) for passive devices.
    action_positions: jnp.ndarray
    # int32 (N_batch,) profile target rows, or (0,) when the spec has no schema.
    profile_target_rows: jnp.ndarray


def batch_profile_values(
    state: EnvState,
    plan: DeviceBatchPlan,
) -> FrozenDict[str, chex.Array]:
    """Return this batch's named ``float32 (N_batch,)`` profile leaves."""
    schema = plan.spec.profile_schema
    if schema is None:
        return freeze({})
    group_values = state.profile_values[schema.group]
    rows = plan.profile_target_rows
    return freeze(
        {signal.name: group_values[signal.name][rows] for signal in schema.signals}
    )


def run_non_controllable_blocks(env, state: EnvState) -> StepBuffers:
    """Run every passive plan and initialize float32 ``(D, ...)`` buffers."""
    net_load = jnp.zeros((env.num_devices,), dtype=jnp.float32)
    if env.passive_device_batch_plans:
        passive_indices = jnp.concatenate(
            [plan.device_indices for plan in env.passive_device_batch_plans]
        )
        passive_values = jnp.concatenate(
            [
                plan.spec.block_class.step_batch(
                    plan.batched_blocks,
                    state,
                    plan.device_indices,
                    batch_profile_values(state, plan),
                )
                for plan in env.passive_device_batch_plans
            ]
        )
        net_load = net_load.at[passive_indices].set(passive_values)

    constraint_shape = (env.num_devices, env.num_agent_constraints)
    missing_margin = jnp.full(
        constraint_shape,
        -jnp.inf,
        dtype=jnp.float32,
    )
    return StepBuffers(
        net_load_contributions=net_load,
        actual_power=jnp.zeros((env.num_devices,), dtype=jnp.float32),
        local_raw_cost=jnp.zeros((env.num_devices,), dtype=jnp.float32),
        raw_constraints=jnp.zeros(constraint_shape, dtype=jnp.float32),
        normalised_constraints=jnp.zeros(constraint_shape, dtype=jnp.float32),
        raw_constraint_margins=missing_margin,
        normalised_constraint_margins=missing_margin,
    )


def constraint_rows(
    env,
    spec: DeviceSpec,
    device_output: Any,
    batch_size: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pack violations and signed margins into float32 ``(N_batch, K)``.

    These are the block's reported signals. Terminal applicability is
    attached during agent aggregation; it does not mask these violations.
    """
    fields = {constraint.name: constraint for constraint in spec.constraints}
    zero = jnp.zeros((batch_size,), dtype=jnp.float32)
    missing = jnp.full((batch_size,), -jnp.inf, dtype=jnp.float32)
    raw_columns: list[jnp.ndarray] = []
    normalised_columns: list[jnp.ndarray] = []
    raw_margin_columns: list[jnp.ndarray] = []
    normalised_margin_columns: list[jnp.ndarray] = []
    for constraint in env.agent_constraint_specs:
        binding = fields.get(constraint.name)
        if binding is None:
            raw_columns.append(zero)
            normalised_columns.append(zero)
            raw_margin_columns.append(missing)
            normalised_margin_columns.append(missing)
        else:
            raw_margin = getattr(device_output, binding.raw_margin_field)
            normalised_margin = getattr(
                device_output,
                binding.normalised_margin_field,
            )
            # Violation is defined once, before owner aggregation, so slack
            # from another device can never cancel an active violation.
            raw_columns.append(jax.nn.relu(raw_margin))
            normalised_columns.append(jax.nn.relu(normalised_margin))
            raw_margin_columns.append(raw_margin)
            normalised_margin_columns.append(normalised_margin)
    if not raw_columns:
        empty = jnp.empty((batch_size, 0), dtype=jnp.float32)
        return empty, empty, empty, empty
    return (
        jnp.stack(raw_columns, axis=1),
        jnp.stack(normalised_columns, axis=1),
        jnp.stack(raw_margin_columns, axis=1),
        jnp.stack(normalised_margin_columns, axis=1),
    )


def run_controllable_blocks(
    env,
    state: EnvState,
    control_components: jnp.ndarray,
    buffers: StepBuffers,
    *,
    uses_requested_power: bool = False,
) -> DeviceOutput:
    """Run static typed batches; every block reads the same current state."""
    state_updates = {
        field: jnp.asarray(getattr(state, field), dtype=jnp.float32)
        for field in env.physical_state_fields
    }
    result_indices: list[jnp.ndarray] = []
    net_loads: list[jnp.ndarray] = []
    raw_costs: list[jnp.ndarray] = []
    actual_power: list[jnp.ndarray] = []
    raw_constraints: list[jnp.ndarray] = []
    normalised_constraints: list[jnp.ndarray] = []
    raw_constraint_margins: list[jnp.ndarray] = []
    normalised_constraint_margins: list[jnp.ndarray] = []

    for plan in env.controllable_device_batch_plans:
        batch_size = int(plan.device_indices.shape[0])
        block_step = (
            plan.spec.block_class.step_from_requested_power
            if uses_requested_power
            else plan.spec.block_class.step
        )
        device_batch_output = jax.vmap(
            block_step,
            in_axes=(0, None, 0, 0, 0),
        )(
            plan.batched_blocks,
            state,
            control_components[plan.action_positions],
            plan.device_indices,
            batch_profile_values(state, plan),
        )
        state_field = plan.spec.state_field

        # Accumulate variant writes into the existing next-state array while
        # keeping all physics reads on the original synchronous state.
        state_updates[state_field] = (
            state_updates[state_field]
            .at[plan.device_indices]
            .set(device_batch_output.next_phys_state)
        )
        (
            raw_rows,
            normalised_rows,
            raw_margin_rows,
            normalised_margin_rows,
        ) = constraint_rows(
            env,
            plan.spec,
            device_batch_output,
            batch_size,
        )
        result_indices.append(plan.device_indices)
        net_loads.append(device_batch_output.net_load_contrib)
        raw_costs.append(device_batch_output.raw_cost)
        actual_power.append(device_batch_output.actual_power)
        raw_constraints.append(raw_rows)
        normalised_constraints.append(normalised_rows)
        raw_constraint_margins.append(raw_margin_rows)
        normalised_constraint_margins.append(normalised_margin_rows)

    indices = jnp.concatenate(result_indices)
    return DeviceOutput(
        state_updates=state_updates,
        buffers=StepBuffers(
            net_load_contributions=buffers.net_load_contributions.at[indices].set(
                jnp.concatenate(net_loads)
            ),
            actual_power=buffers.actual_power.at[indices].set(
                jnp.concatenate(actual_power)
            ),
            local_raw_cost=buffers.local_raw_cost.at[indices].set(
                jnp.concatenate(raw_costs)
            ),
            raw_constraints=buffers.raw_constraints.at[indices].set(
                jnp.concatenate(raw_constraints, axis=0)
            ),
            normalised_constraints=buffers.normalised_constraints.at[indices].set(
                jnp.concatenate(normalised_constraints, axis=0)
            ),
            raw_constraint_margins=buffers.raw_constraint_margins.at[indices].set(
                jnp.concatenate(raw_constraint_margins, axis=0)
            ),
            normalised_constraint_margins=(
                buffers.normalised_constraint_margins.at[indices].set(
                    jnp.concatenate(
                        normalised_constraint_margins,
                        axis=0,
                    )
                )
            ),
        ),
    )


def device_observation_features(
    env,
    state: EnvState,
    remaining_episode_fraction: chex.Array,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return resource, urgency and weather, each shaped (controllable devices,).

    The time input is a fraction of the episode, not a count of steps. Typed
    device batches run independently; their outputs return to control order.
    """
    observation_positions: list[jnp.ndarray] = []
    typed_observations: list[jnp.ndarray] = []
    for plan in env.controllable_device_batch_plans:
        resource, urgency = jax.vmap(
            plan.spec.block_class.observe,
            in_axes=(0, None, 0, None, 0),
        )(
            plan.batched_blocks,
            state,
            plan.device_indices,
            remaining_episode_fraction,
            batch_profile_values(state, plan),
        )
        batch_size = int(plan.device_indices.shape[0])

        observation_positions.append(plan.control_positions)
        typed_observations.append(jnp.stack([resource, urgency], axis=1))
    resource_and_urgency = (
        jnp.zeros((env.num_controllable_devices, 2), dtype=jnp.float32)
        .at[jnp.concatenate(observation_positions)]
        .set(jnp.concatenate(typed_observations, axis=0))
    )

    outdoor_temperature = jnp.zeros((env.num_controllable_devices,), dtype=jnp.float32)
    for plan in env.device_plans_by_type.get("heat_pump", ()):
        outdoor_temp = batch_profile_values(state, plan)["outdoor_temp"]
        target_rows = plan.profile_target_rows
        normalised = (
            outdoor_temp - env.outdoor_temp_min[target_rows]
        ) / env.outdoor_temp_normalisation[target_rows]
        outdoor_temperature = outdoor_temperature.at[plan.control_positions].set(
            normalised
        )
    return (
        resource_and_urgency[:, 0],
        resource_and_urgency[:, 1],
        outdoor_temperature,
    )
