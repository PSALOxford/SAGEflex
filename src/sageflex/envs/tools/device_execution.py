"""Execute exact-size device batches and map agent actions to devices."""

from __future__ import annotations

from typing import Any

import chex
from flax.core import FrozenDict, freeze
import jax
import jax.numpy as jnp

from ..device_catalog import DeviceSpec
from .layout import DeviceBatchPlan
from ..types import DeviceStep, EnvState, StepBuffers


from . import env_validation


def agent_actions_to_control_components(
    env,
    actions: dict[str, chex.Array],
) -> jnp.ndarray:
    """Map public agent actions to the flat device-command layout."""
    if set(actions) != set(env.agents):
        raise ValueError(
            "Actions must have exactly the configured agent keys; "
            f"received {tuple(actions)}."
        )
    for agent, spec in env.action_spec().items():
        action = actions[agent]
        dtype = getattr(action, "dtype", None)
        shape = getattr(action, "shape", None)
        if dtype != spec.dtype or shape != spec.shape:
            raise ValueError(
                f"Action for {agent!r} must have dtype {spec.dtype} and "
                f"shape {spec.shape}; received {dtype} {shape}."
            )
    action_components = env.apply_actions(actions)
    expected_shape = (env.num_action_components,)
    if (
        action_components.shape != expected_shape
        or action_components.dtype != jnp.float32
    ):
        raise ValueError(
            "apply_actions() must return float32 with shape "
            f"{expected_shape}; received {action_components.dtype} "
            f"{action_components.shape}."
        )
    return action_components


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
                env_validation.require_float32_batch(
                    plan.spec.block_class.step_batch(
                        plan.batched_blocks,
                        state,
                        plan.device_indices,
                        batch_profile_values(state, plan),
                    ),
                    f"{plan.spec.type_name}.step_batch result",
                    int(plan.device_indices.shape[0]),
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
    device_step: Any,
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
            raw_margin = env_validation.require_float32_batch(
                getattr(device_step, binding.raw_margin_field),
                (f"{spec.type_name}.{binding.raw_margin_field}"),
                batch_size,
            )
            normalised_margin = env_validation.require_float32_batch(
                getattr(
                    device_step,
                    binding.normalised_margin_field,
                ),
                (f"{spec.type_name}.{binding.normalised_margin_field}"),
                batch_size,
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
) -> DeviceStep:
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
        device_batch_step = jax.vmap(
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
        if state_field is None:
            raise ValueError(
                f"Controllable device {plan.spec.type_name!r} has no state field."
            )
        # Accumulate variant writes into the existing next-state array while
        # keeping all physics reads on the original synchronous state.
        state_updates[state_field] = (
            state_updates[state_field]
            .at[plan.device_indices]
            .set(
                env_validation.require_float32_batch(
                    device_batch_step.next_phys_state,
                    f"{plan.spec.type_name}.next_phys_state",
                    batch_size,
                )
            )
        )
        (
            raw_rows,
            normalised_rows,
            raw_margin_rows,
            normalised_margin_rows,
        ) = constraint_rows(
            env,
            plan.spec,
            device_batch_step,
            batch_size,
        )
        result_indices.append(plan.device_indices)
        net_loads.append(
            env_validation.require_float32_batch(
                device_batch_step.net_load_contrib,
                f"{plan.spec.type_name}.net_load_contrib",
                batch_size,
            )
        )
        raw_costs.append(
            env_validation.require_float32_batch(
                device_batch_step.raw_cost,
                f"{plan.spec.type_name}.raw_cost",
                batch_size,
            )
        )
        actual_power.append(
            env_validation.require_float32_batch(
                device_batch_step.actual_power,
                f"{plan.spec.type_name}.actual_power",
                batch_size,
            )
        )
        raw_constraints.append(raw_rows)
        normalised_constraints.append(normalised_rows)
        raw_constraint_margins.append(raw_margin_rows)
        normalised_constraint_margins.append(normalised_margin_rows)

    indices = jnp.concatenate(result_indices)
    return DeviceStep(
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
