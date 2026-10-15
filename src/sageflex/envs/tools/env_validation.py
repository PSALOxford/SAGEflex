"""Check environment state, observations, and scientific output shapes."""

from __future__ import annotations

from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np

from .transition import CoreTransition
from ..networks.api import NetworkStep, SolverStatus
from ..types import ConstraintValues, EnvState, StepCosts


def require_requested_power(
    env,
    requested_power_kW: chex.Array,
) -> chex.Array:
    """Check the flat requested-power vector used by derivative experiments."""
    expected_shape = (env.num_action_components,)
    dtype = getattr(requested_power_kW, "dtype", None)
    shape = getattr(requested_power_kW, "shape", None)
    if dtype != jnp.float32 or shape != expected_shape:
        raise ValueError(
            "requested_power_kW must be float32 with shape "
            f"{expected_shape}; received {dtype} {shape}."
        )
    return requested_power_kW


def require_float32_batch(
    values: chex.Array,
    value_name: str,
    batch_size: int,
) -> chex.Array:
    """Require one exact scalar-per-device result without coercion."""
    expected_shape = (batch_size,)
    dtype = getattr(values, "dtype", None)
    shape = getattr(values, "shape", None)
    if dtype != jnp.float32 or shape != expected_shape:
        raise ValueError(
            f"{value_name} must be float32 with shape {expected_shape}; "
            f"received {dtype} {shape}."
        )
    return values


def array_metadata(
    value: Any,
    name: str,
) -> tuple[Any, tuple[int, ...]]:
    """Inspect an existing array without converting host values."""
    dtype = getattr(value, "dtype", None)
    shape = getattr(value, "shape", None)
    if dtype is None or shape is None:
        raise TypeError(f"{name} must be an array with explicit dtype and shape.")
    try:
        exact_shape = tuple(shape)
    except TypeError as error:
        raise TypeError(f"{name}.shape must be a tuple-like value.") from error
    return dtype, exact_shape


def tree_signature(tree: Any, name: str) -> tuple[Any, tuple[tuple, ...]]:
    """Return the exact PyTree, shape, and dtype signature used by JAX scans."""
    leaves, tree_def = jax.tree_util.tree_flatten(tree)
    signature: list[tuple[tuple[int, ...], str]] = []
    for leaf_index, leaf in enumerate(leaves):
        dtype, shape = array_metadata(leaf, f"{name} leaf {leaf_index}")
        signature.append((shape, str(dtype)))
    return tree_def, tuple(signature)


def validate_user_state_update(
    env,
    previous_user_state: Any,
    next_user_state: Any,
) -> None:
    """Require user state to remain an exact-shape, exact-dtype JAX PyTree."""
    previous_signature = tree_signature(previous_user_state, "previous user_state")
    next_signature = tree_signature(next_user_state, "next user_state")
    if previous_signature != next_signature:
        raise ValueError(
            "update_user_state() changed the user_state "
            "PyTree, shape, or dtype. JAX scan carry structure must be fixed; "
            f"previous={previous_signature}, next={next_signature}."
        )


def require_float32_shape(
    value: chex.Array,
    name: str,
    shape: tuple[int, ...],
) -> None:
    dtype, received_shape = array_metadata(value, name)
    if dtype != jnp.float32 or received_shape != shape:
        raise ValueError(
            f"{name} must have dtype float32 and shape {shape}; received "
            f"{dtype} {received_shape}."
        )


def require_bool_shape(
    value: chex.Array,
    name: str,
    shape: tuple[int, ...],
) -> None:
    dtype, received_shape = array_metadata(value, name)
    if dtype != jnp.bool_ or received_shape != shape:
        raise ValueError(
            f"{name} must have dtype bool and shape {shape}; received "
            f"{dtype} {received_shape}."
        )


def require_int32_shape(
    value: chex.Array,
    name: str,
    shape: tuple[int, ...],
) -> None:
    dtype, received_shape = array_metadata(value, name)
    if dtype != jnp.int32 or received_shape != shape:
        raise ValueError(
            f"{name} must have dtype int32 and shape {shape}; received "
            f"{dtype} {received_shape}."
        )


def validate_physical_network_step(
    env,
    previous_network_state: Any,
    network_step: NetworkStep,
) -> None:
    """Validate the common numerical result before task interpretation."""
    if not isinstance(network_step, NetworkStep):
        raise TypeError("NetworkBlock.step() must return NetworkStep.")
    if not isinstance(network_step.status, SolverStatus):
        raise TypeError("NetworkStep.status must be SolverStatus.")
    if tree_signature(
        previous_network_state, "previous network state"
    ) != tree_signature(network_step.state, "next network state"):
        raise ValueError(
            "NetworkBlock.step() changed its state PyTree, shape, or dtype."
        )
    require_float32_shape(network_step.substation_p_kW, "substation_p_kW", ())
    require_float32_shape(network_step.substation_q_kVAr, "substation_q_kVAr", ())
    require_bool_shape(network_step.status.converged, "solver converged", ())
    require_float32_shape(network_step.status.residual, "solver residual", ())
    require_int32_shape(network_step.status.iterations, "solver iterations", ())
    tree_signature(network_step.measurements, "network measurements")


def validate_network_result(env, previous_network_state, network_step):
    """Check shapes and mark out-of-domain substation power as a failed solve."""
    validate_physical_network_step(env, previous_network_state, network_step)
    output_domain_valid = jnp.logical_and(
        jnp.abs(network_step.substation_p_kW)
        <= env.network_numeric_bounds.substation_p_abs_kW,
        jnp.abs(network_step.substation_q_kVAr)
        <= env.network_numeric_bounds.substation_q_abs_kVAr,
    )
    return network_step.replace(
        status=network_step.status.replace(
            converged=jnp.logical_and(
                network_step.status.converged, output_domain_valid
            ),
        ),
    )


def validate_observations(
    env,
    observations: dict[str, chex.Array],
) -> None:
    """Validate the policy-facing observation boundary before compilation."""
    if set(observations) != set(env.agents):
        raise ValueError(
            "Observations must have exactly the configured agent keys; "
            f"received {tuple(observations)}."
        )
    for agent, observation in observations.items():
        dtype, shape = array_metadata(observation, f"observation[{agent!r}]")
        if dtype != jnp.float32 or len(shape) != 1:
            raise ValueError(
                f"Observation for {agent!r} must be a rank-one float32 "
                f"array; received {dtype} {shape}."
            )


def validate_researcher_transition(
    env,
    previous_state: EnvState,
    transition: CoreTransition,
) -> None:
    """Validate one transition returned by researcher-selectable logic."""
    if not isinstance(transition, CoreTransition):
        raise TypeError("step_env() must return CoreTransition.")
    previous_state_signature = tree_signature(previous_state, "previous state")
    next_state_signature = tree_signature(transition.next_state, "next state")
    if previous_state_signature != next_state_signature:
        raise ValueError("step_env() changed the State PyTree, shape, or dtype.")
    validate_observations(env, transition.observations)

    if set(transition.rewards) != set(env.agents):
        raise ValueError("Rewards must have exactly the configured agent keys.")
    for agent, reward in transition.rewards.items():
        require_float32_shape(reward, f"reward[{agent!r}]", ())

    validate_costs(env, transition.costs)
    validate_constraints(env, transition.constraints)
    require_bool_shape(transition.terminated, "terminated", ())
    tree_signature(transition.telemetry_context, "telemetry_context")


def validate_costs(env, costs: StepCosts) -> None:
    """Require the fixed float32 cost shapes consumed by learners."""
    if not isinstance(costs, StepCosts):
        raise TypeError("CoreTransition.costs must be StepCosts.")
    agent_shape = (env.num_agents,)
    require_float32_shape(costs.normalised_agent, "normalised_agent costs", agent_shape)
    require_float32_shape(costs.raw_agent, "raw_agent costs", agent_shape)
    require_float32_shape(
        costs.normalised_global_extra,
        "normalised_global_extra cost",
        (),
    )
    require_float32_shape(costs.raw_global_extra, "raw_global_extra cost", ())


def validate_constraints(env, values: ConstraintValues) -> None:
    """Require exact names, dtypes, and axes for every constraint field."""
    if not isinstance(values, ConstraintValues):
        raise TypeError("CoreTransition.constraints must be ConstraintValues.")
    normalised_agent_names = set(env.agent_constraint_names)
    raw_agent_names = {constraint.raw_name for constraint in env.agent_constraint_specs}
    normalised_global_names = set(env.global_constraint_names)
    raw_global_names = set(env.global_constraint_raw_names.values())
    expected_names = (
        (values.normalised_agent_violations, normalised_agent_names),
        (values.raw_agent_violations, raw_agent_names),
        (values.normalised_global_violations, normalised_global_names),
        (values.raw_global_violations, raw_global_names),
        (values.normalised_agent_margins, normalised_agent_names),
        (values.raw_agent_margins, raw_agent_names),
        (values.normalised_global_margins, normalised_global_names),
        (values.raw_global_margins, raw_global_names),
        (values.agent_applicability, normalised_agent_names),
        (values.global_applicability, normalised_global_names),
    )
    for mapping, names in expected_names:
        if set(mapping) != names:
            raise ValueError(
                "Constraint keys do not match the configured static schema; "
                f"expected {tuple(sorted(names))}, received "
                f"{tuple(sorted(mapping))}."
            )

    agent_shape = (env.num_agents,)
    agent_float_fields = (
        values.normalised_agent_violations,
        values.raw_agent_violations,
        values.normalised_agent_margins,
        values.raw_agent_margins,
    )
    global_float_fields = (
        values.normalised_global_violations,
        values.raw_global_violations,
        values.normalised_global_margins,
        values.raw_global_margins,
    )
    for field in agent_float_fields:
        for name, value in field.items():
            require_float32_shape(value, name, agent_shape)
    for field in global_float_fields:
        for name, value in field.items():
            require_float32_shape(value, name, ())
    for name, value in values.agent_applicability.items():
        require_bool_shape(value, name, agent_shape)
    for name, value in values.global_applicability.items():
        require_bool_shape(value, name, ())


def validated_global_observation(
    env, state: EnvState, observations: dict[str, chex.Array]
) -> chex.Array:
    """Check the author's central input, using reset to establish its width."""
    central_observation = env.get_global_state(state, observations)
    dtype, shape = array_metadata(central_observation, "global observation")
    if dtype != jnp.float32 or len(shape) != 1:
        raise ValueError("Global observation must be a rank-one float32 array.")
    if env._protocol_specs is not None:
        expected_shape = env._protocol_specs[2].global_observation.shape
        if shape != expected_shape:
            raise ValueError(
                f"Global observation shape must remain {expected_shape}; got {shape}."
            )
    return central_observation


def validate_telemetry(env, telemetry: dict[str, chex.Array]) -> None:
    """Require telemetry to match its declared static key/shape/dtype schema."""
    schema = env.telemetry_schema()
    expected_names = tuple(field.name for field in schema)
    if len(set(expected_names)) != len(expected_names):
        raise ValueError("Telemetry schema field names must be unique.")
    if set(telemetry) != set(expected_names):
        raise ValueError(
            "Telemetry keys must match the declared schema exactly; expected "
            f"{expected_names}, received {tuple(telemetry)}."
        )
    axis_sizes = {
        "agent": env.num_agents,
        "device": env.num_devices,
        "controllable_device": env.num_controllable_devices,
    }
    for field in schema:
        unknown_axes = {
            axis
            for axis in field.shape
            if isinstance(axis, str) and axis not in axis_sizes
        }
        if unknown_axes:
            raise ValueError(
                f"Telemetry {field.name!r} uses unknown axes "
                f"{tuple(sorted(unknown_axes))}."
            )
        expected_shape = tuple(
            axis_sizes[axis] if isinstance(axis, str) else axis for axis in field.shape
        )
        value = telemetry[field.name]
        dtype, shape = array_metadata(value, f"Telemetry {field.name!r}")
        if dtype != jnp.dtype(field.dtype) or shape != expected_shape:
            raise ValueError(
                f"Telemetry {field.name!r} must have dtype {field.dtype} and "
                f"shape {expected_shape}; received {dtype} {shape}."
            )


def validate_initial_state_arrays(
    env,
    init_state_arrays: tuple[chex.Array, ...],
) -> tuple[jnp.ndarray, ...]:
    """Validate an explicit host initial state against the device domain."""
    if not isinstance(init_state_arrays, tuple):
        raise TypeError("init_state_arrays must be a tuple.")
    if len(init_state_arrays) != len(env.physical_state_fields):
        raise ValueError(
            f"init_state_arrays must contain {len(env.physical_state_fields)} "
            f"arrays in field order {env.physical_state_fields}."
        )

    validated: list[jnp.ndarray] = []
    for field, values in zip(
        env.physical_state_fields,
        init_state_arrays,
        strict=True,
    ):
        host_values = np.asarray(values)
        expected_shape = (env.num_devices,)
        if host_values.shape != expected_shape:
            raise ValueError(
                f"init_state_arrays[{field!r}] must have shape "
                f"{expected_shape}, got {host_values.shape}."
            )
        if host_values.dtype != np.float32:
            raise ValueError(
                f"init_state_arrays[{field!r}] must be float32, got "
                f"{host_values.dtype}."
            )
        if not np.all(np.isfinite(host_values)):
            raise ValueError(f"init_state_arrays[{field!r}] must be finite.")
        lower = np.asarray(env.state_lower_bounds[field], dtype=np.float32)
        upper = np.asarray(env.state_upper_bounds[field], dtype=np.float32)
        if not np.all((host_values >= lower) & (host_values <= upper)):
            raise ValueError(
                f"init_state_arrays[{field!r}] must lie within the "
                "configured device bounds."
            )
        validated.append(jnp.asarray(host_values, dtype=jnp.float32))
    return tuple(validated)


def validated_observations(
    env,
    state: EnvState,
    voltage_observation: chex.Array,
) -> dict[str, chex.Array]:
    """Apply and validate the environment's observation model."""
    observations = env.get_obs(state, voltage_observation)
    validate_observations(env, observations)
    return observations
