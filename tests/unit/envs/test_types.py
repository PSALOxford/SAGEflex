"""Contract tests for the standalone SAGEflex environment value types."""

from __future__ import annotations

from typing import Any

from flax import struct
from flax.core import freeze
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs.types import (
    ArraySpec,
    ConstraintValues,
    EnvState,
    StepCosts,
    TimeStep,
    array_spec,
    tree_specs,
)


@struct.dataclass
class _HEMSEnvState(EnvState):
    substation_p_kW: jax.Array  # float32 scalar


def _float_scalar(value: float = 0.0) -> jax.Array:
    return jnp.asarray(value, dtype=jnp.float32)


def _state(num_agents: int = 2, num_devices: int = 3) -> EnvState:
    device_values = jnp.arange(num_devices, dtype=jnp.float32)
    agent_values = jnp.arange(num_agents, dtype=jnp.float32)
    return EnvState(
        t=jnp.asarray(0, dtype=jnp.int32),
        stored_energy_kWh=device_values,
        indoor_temperature_degC=device_values + 20.0,
        previous_generator_power_kW=device_values,
        profile_values=freeze(
            {
                "agent": {
                    "import_price": agent_values + 0.2,
                    "export_price": agent_values + 0.1,
                },
                "demand": {"demand": device_values},
                "solar": {"solar": device_values},
                "heat_pump": {"outdoor_temp": device_values + 10.0},
            }
        ),
        user_state={"temperature_bias": _float_scalar()},
    )


def _constraints(num_agents: int = 2) -> ConstraintValues:
    agent_float = {
        "stored_energy_kWh": jnp.arange(num_agents, dtype=jnp.float32),
    }
    global_float = {"substation": _float_scalar(0.25)}
    return ConstraintValues(
        normalised_agent_violations=agent_float,
        raw_agent_violations=agent_float,
        normalised_global_violations=global_float,
        raw_global_violations=global_float,
        normalised_agent_margins=agent_float,
        raw_agent_margins=agent_float,
        normalised_global_margins=global_float,
        raw_global_margins=global_float,
        agent_applicability={
            "stored_energy_kWh": jnp.ones((num_agents,), dtype=jnp.bool_),
        },
        global_applicability={"substation": jnp.asarray(True, dtype=jnp.bool_)},
    )


def _time_step(index: jax.Array | int = 0, num_agents: int = 2) -> TimeStep:
    index = jnp.asarray(index, dtype=jnp.float32)
    agent_costs = jnp.arange(num_agents, dtype=jnp.float32) + index
    return TimeStep(
        observations={
            "home_0": jnp.asarray([1.0, 2.0], dtype=jnp.float32) + index,
            "home_1": jnp.asarray([3.0, 4.0, 5.0], dtype=jnp.float32) + index,
        },
        global_observation=jnp.arange(5, dtype=jnp.float32) + index,
        rewards={
            "home_0": -index,
            "home_1": -(index + 1.0),
        },
        first=jnp.asarray(False, dtype=jnp.bool_),
        terminated=jnp.asarray(False, dtype=jnp.bool_),
        truncated=jnp.asarray(False, dtype=jnp.bool_),
        discount=_float_scalar(1.0),
        costs=StepCosts(
            normalised_agent=agent_costs,
            raw_agent=agent_costs * 10.0,
            normalised_global_extra=_float_scalar(),
            raw_global_extra=_float_scalar(),
        ),
        constraints=_constraints(num_agents),
    )


def _assert_spec(
    spec: ArraySpec,
    shape: tuple[int, ...],
    dtype: Any,
) -> None:
    assert spec == ArraySpec(shape=shape, dtype=np.dtype(dtype))


def test_env_state_is_a_fixed_dtype_pytree() -> None:
    state = _state()
    specs = tree_specs(state)

    assert jax.tree.structure(state) == jax.tree.structure(_state())
    _assert_spec(specs.t, (), np.int32)
    for field_name in (
        "stored_energy_kWh",
        "indoor_temperature_degC",
        "previous_generator_power_kW",
    ):
        _assert_spec(getattr(specs, field_name), (3,), np.float32)
    _assert_spec(specs.profile_values["demand"]["demand"], (3,), np.float32)
    _assert_spec(specs.profile_values["solar"]["solar"], (3,), np.float32)
    _assert_spec(
        specs.profile_values["heat_pump"]["outdoor_temp"],
        (3,),
        np.float32,
    )
    _assert_spec(
        specs.profile_values["agent"]["import_price"],
        (2,),
        np.float32,
    )
    _assert_spec(
        specs.profile_values["agent"]["export_price"],
        (2,),
        np.float32,
    )
    _assert_spec(specs.user_state["temperature_bias"], (), np.float32)


def test_hems_state_can_append_network_specific_fields() -> None:
    state = _HEMSEnvState(
        **vars(_state()),
        substation_p_kW=_float_scalar(2.0),
    )

    assert isinstance(state, EnvState)
    _assert_spec(array_spec(state.substation_p_kW), (), np.float32)


def test_timestep_has_exact_public_shapes_and_dtypes() -> None:
    specs = tree_specs(_time_step())

    _assert_spec(specs.observations["home_0"], (2,), np.float32)
    _assert_spec(specs.observations["home_1"], (3,), np.float32)
    _assert_spec(specs.global_observation, (5,), np.float32)
    for reward in specs.rewards.values():
        _assert_spec(reward, (), np.float32)
    for boundary in (
        specs.first,
        specs.terminated,
        specs.truncated,
    ):
        _assert_spec(boundary, (), np.bool_)
    _assert_spec(specs.discount, (), np.float32)
    _assert_spec(specs.costs.normalised_agent, (2,), np.float32)
    _assert_spec(specs.costs.raw_agent, (2,), np.float32)
    _assert_spec(specs.costs.normalised_global_extra, (), np.float32)
    _assert_spec(specs.costs.raw_global_extra, (), np.float32)

    constraints = specs.constraints
    for values in (
        constraints.normalised_agent_violations,
        constraints.raw_agent_violations,
        constraints.normalised_agent_margins,
        constraints.raw_agent_margins,
    ):
        _assert_spec(values["stored_energy_kWh"], (2,), np.float32)
    for values in (
        constraints.normalised_global_violations,
        constraints.raw_global_violations,
        constraints.normalised_global_margins,
        constraints.raw_global_margins,
    ):
        _assert_spec(values["substation"], (), np.float32)
    _assert_spec(constraints.agent_applicability["stored_energy_kWh"], (2,), np.bool_)
    _assert_spec(constraints.global_applicability["substation"], (), np.bool_)


def test_env_values_are_valid_jit_inputs_and_outputs() -> None:
    @jax.jit
    def advance(state: EnvState, time_step: TimeStep) -> tuple[EnvState, TimeStep]:
        next_state = state.replace(
            t=state.t + jnp.asarray(1, dtype=jnp.int32),
        )
        next_time_step = time_step.replace(
            first=jnp.asarray(False, dtype=jnp.bool_),
            discount=time_step.discount * _float_scalar(0.5),
        )
        return next_state, next_time_step

    next_state, next_time_step = advance(_state(), _time_step())

    assert int(next_state.t) == 1
    assert float(next_time_step.discount) == 0.5
    assert jax.tree.structure(next_state) == jax.tree.structure(_state())
    assert jax.tree.structure(next_time_step) == jax.tree.structure(_time_step())


def test_vmap_batches_one_global_observation_per_environment() -> None:
    batched = jax.jit(jax.vmap(_time_step))(jnp.arange(4, dtype=jnp.int32))

    assert batched.observations["home_0"].shape == (4, 2)
    assert batched.observations["home_1"].shape == (4, 3)
    assert batched.global_observation.shape == (4, 5)
    assert batched.costs.normalised_agent.shape == (4, 2)
    assert batched.constraints.normalised_agent_margins["stored_energy_kWh"].shape == (
        4,
        2,
    )
    assert batched.constraints.normalised_global_margins["substation"].shape == (4,)


def test_tree_specs_preserves_recursive_container_structure() -> None:
    tree = {
        "array": jnp.zeros((2, 3), dtype=jnp.float32),
        "nested": (jnp.asarray(4, dtype=jnp.int32),),
    }

    specs = tree_specs(tree)

    assert tuple(specs) == ("array", "nested")
    _assert_spec(specs["array"], (2, 3), np.float32)
    _assert_spec(specs["nested"][0], (), np.int32)
