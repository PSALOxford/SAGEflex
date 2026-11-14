"""Focused tests for the explicit typed-device execution protocol."""

from sageflex.env_tools import device_batching

from dataclasses import dataclass, replace
from typing import Any, Mapping

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import DeviceNumericBounds
from sageflex.devices import DEVICE_SPECS
from sageflex.devices.types import DeviceSpec
from sageflex.devices.types import BlockStepResult
from sageflex.envs.hems import HEMS
from sageflex.networks import (
    CopperPlateMeasurements,
    NetworkNumericBounds,
    PowerFlowOutput,
    SolverStatus,
)
from sageflex.networks.api import validate_meter_injections
from sageflex.env_tools.spaces import Box, MultiDiscrete

from .test_env_base import _episode_step, _params, _provider_for


def _battery(
    device_name: str,
    *,
    capacity: float = 20.0,
    end_soc_target: float = 5.0,
    use_nonlinear_efficiency: bool = False,
    device_safe_clipping: bool = True,
) -> dict[str, Any]:
    return {
        "type": "battery",
        "device_name": device_name,
        "capacity": capacity,
        "end_soc_target": end_soc_target,
        "max_power": 5.0,
        "use_nonlinear_efficiency": use_nonlinear_efficiency,
        "device_safe_clipping": device_safe_clipping,
    }


def _heat_pump(device_name: str) -> dict[str, Any]:
    return {
        "type": "heat_pump",
        "device_name": device_name,
        "theta_r": 20.0,
        "p_rated": 4.0,
    }


def _generator(device_name: str) -> dict[str, Any]:
    return {
        "type": "gen",
        "device_name": device_name,
        "p_min": 0.0,
        "p_max": 5.0,
    }


def _hems(
    agent_configs: list[dict[str, Any]],
    *,
    hours: int = 24,
    dt: float = 1.0,
    capacity_scale: float = 1.0,
    split_episode_count: int = 3,
    action_type: str = "continuous",
    device_specs=DEVICE_SPECS,
) -> HEMS:
    episode_length = int(round(hours / dt))
    environment_class = _hems_class(device_specs)
    profile_device_specs = (
        device_specs if isinstance(device_specs, tuple) else DEVICE_SPECS
    )
    return environment_class(
        agent_configs=agent_configs,
        hours=hours,
        dt=dt,
        environment_parameters=_params(capacity_scale=capacity_scale),
        episode_provider=_provider_for(
            agent_configs,
            episode_length=episode_length,
            split_episode_count=split_episode_count,
            device_specs=profile_device_specs,
        ),
        action_type=action_type,
    )


def _hems_class(device_specs):
    """Create a test environment whose class owns the requested device schema."""
    if device_specs is DEVICE_SPECS:
        return HEMS

    class ConfiguredHEMS(HEMS):
        pass

    ConfiguredHEMS.device_specs = device_specs
    return ConfiguredHEMS


def _reset(env: HEMS, *, stored_energy_kWh: float | None = None):
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    if stored_energy_kWh is not None:
        state = state.replace(
            stored_energy_kWh=jnp.full(
                (env.num_devices,), stored_energy_kWh, dtype=jnp.float32
            )
        )
    return state


def _jitted_step(env: HEMS, state, action: jax.Array):
    return env.step(
        jax.random.PRNGKey(1),
        state,
        {env.agents[0]: action},
        _episode_step(env.episode_provider, 1),
    )


def test_batch_plan_uses_catalog_protocol_not_config_order():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _generator("generator"),
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 3.0,
                },
                _battery("battery"),
                {
                    "type": "solar",
                    "device_name": "solar",
                    "peak_power_kW": 2.0,
                },
                _heat_pump("heat_pump"),
            ],
        }
    ]
    env = _hems(configs)

    expected = (
        ("demand", [1], [], [0]),
        ("solar", [3], [], [0]),
        ("battery", [2], [1], []),
        ("heat_pump", [4], [2], [0]),
        ("gen", [0], [0], []),
    )
    assert tuple(plan.spec.type_name for plan in env.device_batch_plans) == tuple(
        item[0] for item in expected
    )
    for plan, (_, device_indices, control_positions, profile_target_rows) in zip(
        env.device_batch_plans,
        expected,
    ):
        assert plan.device_indices.dtype == jnp.int32
        assert plan.device_indices.ndim == 1
        assert plan.control_positions.dtype == jnp.int32
        assert plan.control_positions.ndim == 1
        assert plan.profile_target_rows.dtype == jnp.int32
        assert plan.profile_target_rows.ndim == 1
        np.testing.assert_array_equal(plan.device_indices, device_indices)
        np.testing.assert_array_equal(
            plan.control_positions,
            control_positions,
        )
        np.testing.assert_array_equal(
            plan.profile_target_rows,
            profile_target_rows,
        )


@pytest.mark.parametrize(
    ("variant", "initial_soc", "expected_soc"),
    [
        (
            {"use_nonlinear_efficiency": True},
            5.0,
            np.asarray([9.75, 9.75, 9.5], dtype=np.float32),
        ),
        (
            {"device_safe_clipping": False},
            9.0,
            np.asarray([10.0, 10.0, 13.75], dtype=np.float32),
        ),
    ],
    ids=("nonlinear-efficiency", "safe-clipping-disabled"),
)
def test_static_battery_variants_split_without_overwriting_state(
    variant: dict[str, Any],
    initial_soc: float,
    expected_soc: np.ndarray,
):
    variant_battery = _battery("battery_variant", capacity=10.0)
    variant_battery.update(variant)
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery("battery_a", capacity=10.0),
                _battery("battery_b", capacity=10.0),
                variant_battery,
            ],
        }
    ]
    env = _hems(configs)

    plans = env.device_plans_by_type["battery"]
    assert len(plans) == 2
    np.testing.assert_array_equal(plans[0].device_indices, [0, 1])
    np.testing.assert_array_equal(plans[0].control_positions, [0, 1])
    np.testing.assert_array_equal(plans[1].device_indices, [2])
    np.testing.assert_array_equal(plans[1].control_positions, [2])

    state = _reset(env, stored_energy_kWh=initial_soc)
    next_state, _ = _jitted_step(
        env,
        state,
        jnp.ones((3,), dtype=jnp.float32),
    )
    np.testing.assert_allclose(next_state.stored_energy_kWh, expected_soc, rtol=1e-6)


def test_horizon_and_scaled_battery_defaults_reach_the_block_and_initial_state():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_default",
                }
            ],
        }
    ]
    env = _hems(configs, hours=24, dt=0.25, capacity_scale=2.0)
    block = env.all_device_instances[0]

    assert env.episode_length == 96
    assert float(block.episode_length) == pytest.approx(96.0)
    assert float(block.battery_capacity) == pytest.approx(20.0)
    assert float(block.end_soc_target) == pytest.approx(10.0)
    state_arrays = env.initial_state_arrays(use_random_perturbation=False)
    soc_position = env.physical_state_fields.index("stored_energy_kWh")
    assert float(state_arrays[soc_position][0]) == pytest.approx(10.0)


def test_heat_pump_terminal_target_may_be_outside_step_comfort_band() -> None:
    env = _hems(
        [
            {
                "agent_name": "home",
                "devices": [
                    {
                        **_heat_pump("hp"),
                        "theta_r": 20.0,
                        "deadband": 1.0,
                        "end_temp_target": 22.0,
                    }
                ],
            }
        ]
    )

    assert env.all_device_instances[0].end_temp_target == 22.0


def test_zero_battery_end_target_has_finite_terminal_metrics() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery(
                    "battery",
                    capacity=10.0,
                    end_soc_target=0.0,
                )
            ],
        }
    ]
    env = _hems(configs, hours=2)
    state = _reset(env, stored_energy_kWh=0.0)
    state, _ = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    _, time_step = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )

    assert bool(
        jnp.all(jnp.isfinite(time_step.constraints.normalised_agent_margins["soc_end"]))
    )


@dataclass(frozen=True, slots=True)
class BlockFixedLoad:
    """Test-only passive block proving the coordinator's extension surface."""

    power_kW: float

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scale: float,
        default_action_type: str,
    ) -> "BlockFixedLoad":
        del dt, episode_length, capacity_scale, default_action_type
        return cls(power_kW=float(config["power_kW"]))

    def metadata_values(self) -> tuple[float, float, float, float]:
        return self.power_kW, 0.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(abs(self.power_kW)),
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def step_batch(
        blocks: tuple["BlockFixedLoad", ...],
        global_state: Any,
        device_indices: jax.Array,
        profile_values: Mapping[str, jax.Array],
    ) -> jax.Array:
        del global_state, profile_values
        # Device indices define the exact passive batch shape; each block owns
        # one immutable scalar load and returns positive net demand in kW.
        assert len(blocks) == device_indices.shape[0]
        return jnp.asarray(
            [block.power_kW for block in blocks],
            dtype=jnp.float32,
        )


_FIXED_LOAD_SPEC = DeviceSpec(
    type_name="fixed_load",
    block_class=BlockFixedLoad,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=5,
    q_over_p=0.2,
)


def test_new_passive_spec_batches_and_steps_without_coordinator_changes():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery("battery"),
                {
                    "type": "fixed_load",
                    "device_name": "fixed_2kW",
                    "power_kW": 2.0,
                },
                {
                    "type": "fixed_load",
                    "device_name": "fixed_3kW",
                    "power_kW": 3.0,
                },
            ],
        }
    ]
    device_specs = (*DEVICE_SPECS, _FIXED_LOAD_SPEC)
    env = _hems(configs, device_specs=device_specs)

    assert env.action_space("home").shape == (1,)
    assert tuple(plan.spec.type_name for plan in env.device_batch_plans) == (
        "fixed_load",
        "battery",
    )
    assert len(env.passive_device_batch_plans) == 1
    plan = env.passive_device_batch_plans[0]
    assert plan.spec is _FIXED_LOAD_SPEC
    assert plan.device_indices.shape == (2,)
    assert plan.device_indices.dtype == jnp.int32
    np.testing.assert_array_equal(plan.device_indices, [1, 2])
    assert env.device_q_over_p.shape == (3,)
    assert env.device_q_over_p.dtype == jnp.float32

    state = _reset(env, stored_energy_kWh=5.0)
    next_state, time_step = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    assert float(next_state.substation_p_kW) == pytest.approx(5.0)
    np.testing.assert_allclose(
        time_step.costs.raw_agent,
        np.asarray([1.0], dtype=np.float32),
    )


def test_device_spec_subset_keeps_the_standard_state_shape():
    generator_spec = next(spec for spec in DEVICE_SPECS if spec.type_name == "gen")
    configs = [
        {
            "agent_name": "home",
            "devices": [_generator("generator")],
        }
    ]
    env = _hems(configs, device_specs=(generator_spec,))
    state = _reset(env)

    assert env.physical_state_fields == (
        "stored_energy_kWh",
        "indoor_temperature_degC",
        "previous_generator_power_kW",
    )
    assert state.stored_energy_kWh.shape == (1,)
    assert state.indoor_temperature_degC.shape == (1,)
    assert state.previous_generator_power_kW.shape == (1,)

    next_state, _ = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    assert next_state.stored_energy_kWh.shape == (1,)
    assert next_state.indoor_temperature_degC.shape == (1,)
    assert next_state.previous_generator_power_kW.shape == (1,)


def test_constraint_buffers_preserve_legacy_values_and_info_keys():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {**_generator("generator"), "ramp_up": 0.1, "ramp_down": 0.1},
                _battery("battery"),
                _heat_pump("heat_pump"),
            ],
        }
    ]
    env = _hems(configs)
    state = _reset(env).replace(
        stored_energy_kWh=jnp.asarray([0.0, 19.5, 0.0], dtype=jnp.float32),
        indoor_temperature_degC=jnp.asarray([0.0, 0.0, 10.0], dtype=jnp.float32),
        previous_generator_power_kW=jnp.zeros((3,), dtype=jnp.float32),
    )
    actions = {"home": jnp.asarray([1.0, 1.0, -1.0], dtype=jnp.float32)}

    device_output = env.device_step(state, jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    metrics = env.aggregate_agent_metrics(state, device_output.buffers)
    action_components = env.apply_actions(jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    # Reconstruct violation buffers directly from the authoritative signed
    # margins, independently of the coordinator's aggregation path.
    legacy_raw = jnp.zeros(
        (env.num_devices, env.num_agent_constraints), dtype=jnp.float32
    )
    legacy_normalised = jnp.zeros_like(legacy_raw)
    for plan in env.controllable_device_batch_plans:
        result = jax.vmap(
            plan.spec.block_class.step,
            in_axes=(0, None, 0, 0, 0),
        )(
            plan.batched_blocks,
            state,
            action_components[plan.action_positions],
            plan.device_indices,
            device_batching.batch_profile_values(state, plan),
        )
        for constraint in plan.spec.constraints:
            column = env.constraint_index[constraint.name]
            legacy_raw = legacy_raw.at[plan.device_indices, column].set(
                jax.nn.relu(
                    jnp.ravel(
                        jnp.asarray(
                            getattr(result, constraint.raw_margin_field),
                            dtype=jnp.float32,
                        )
                    )
                )
            )
            legacy_normalised = legacy_normalised.at[plan.device_indices, column].set(
                jax.nn.relu(
                    jnp.ravel(
                        jnp.asarray(
                            getattr(
                                result,
                                constraint.normalised_margin_field,
                            ),
                            dtype=jnp.float32,
                        )
                    )
                )
            )

    legacy_agent_raw = (
        jnp.zeros((env.num_agents, env.num_agent_constraints), dtype=jnp.float32)
        .at[env.device_to_agent]
        .add(legacy_raw)
    )
    legacy_agent_normalised = (
        jnp.zeros_like(legacy_agent_raw).at[env.device_to_agent].add(legacy_normalised)
    )

    assert env.num_agent_constraints == 5
    assert device_output.buffers.raw_constraints.shape == (3, 5)
    assert device_output.buffers.raw_constraints.dtype == jnp.float32
    assert device_output.buffers.normalised_constraints.shape == (3, 5)
    assert device_output.buffers.normalised_constraints.dtype == jnp.float32
    assert metrics.raw_constraints.shape == (1, 5)
    assert metrics.normalised_constraints.shape == (1, 5)
    np.testing.assert_allclose(device_output.buffers.raw_constraints, legacy_raw)
    np.testing.assert_allclose(
        device_output.buffers.normalised_constraints,
        legacy_normalised,
    )
    np.testing.assert_allclose(metrics.raw_constraints, legacy_agent_raw)
    np.testing.assert_allclose(
        metrics.normalised_constraints,
        legacy_agent_normalised,
    )

    next_state, time_step = _jitted_step(
        env,
        state,
        actions["home"],
    )
    assert set(time_step.constraints.normalised_agent_violations) == {
        "soc_step",
        "soc_end",
        "temp_step",
        "temp_end",
        "gen_ramp",
    }
    assert set(time_step.constraints.raw_agent_violations) == {
        "soc_step_kWh",
        "soc_end_kWh",
        "temp_step_degC",
        "temp_end_degC",
        "gen_ramp_kW",
    }
    for constraint_index, constraint in enumerate(env.agent_constraint_specs):
        np.testing.assert_allclose(
            time_step.constraints.raw_agent_violations[constraint.raw_name],
            legacy_agent_raw[:, constraint_index],
        )
        np.testing.assert_allclose(
            time_step.constraints.normalised_agent_violations[constraint.name],
            legacy_agent_normalised[:, constraint_index],
            rtol=1e-6,
            atol=1e-7,
        )
    for state_field, expected_values in device_output.state_updates.items():
        np.testing.assert_allclose(getattr(next_state, state_field), expected_values)
    expected_rewards = -metrics.raw_cost / env.mean_power_scale * 0.2
    np.testing.assert_allclose(time_step.rewards["home"], expected_rewards[0])


def test_multi_agent_actions_and_observation_rows_follow_configured_control_order():
    configs = [
        {
            "agent_name": "home_a",
            "devices": [
                {
                    "type": "demand",
                    "device_name": "demand_a",
                    "peak_power_kW": 3.0,
                },
                _generator("generator_a"),
                {
                    "type": "solar",
                    "device_name": "solar_a",
                    "peak_power_kW": 2.0,
                },
                _battery("battery_a"),
                _heat_pump("heat_pump_a"),
            ],
        },
        {
            "agent_name": "home_b",
            "devices": [
                _battery("battery_b"),
                {
                    "type": "demand",
                    "device_name": "demand_b",
                    "peak_power_kW": 4.0,
                },
                _heat_pump("heat_pump_b"),
                _generator("generator_b"),
                {
                    "type": "solar",
                    "device_name": "solar_b",
                    "peak_power_kW": 1.0,
                },
            ],
        },
    ]
    env = _hems(configs)
    actions = {
        "home_a": jnp.asarray([0.11, 0.22, 0.33], dtype=jnp.float32),
        "home_b": jnp.asarray([0.44, 0.55, 0.66], dtype=jnp.float32),
    }

    action_components = env.apply_actions(jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    assert action_components.shape == (6,)
    assert action_components.dtype == jnp.float32
    np.testing.assert_allclose(
        action_components,
        np.asarray(
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66],
            dtype=np.float32,
        ),
    )

    state = _reset(env).replace(
        stored_energy_kWh=jnp.zeros((10,), dtype=jnp.float32)
        .at[3]
        .set(4.0)
        .at[5]
        .set(10.0),
        indoor_temperature_degC=(
            jnp.zeros((10,), dtype=jnp.float32).at[4].set(21.0).at[7].set(19.0)
        ),
        previous_generator_power_kW=(
            jnp.zeros((10,), dtype=jnp.float32).at[1].set(1.0).at[8].set(4.0)
        ),
    )
    observations = env.get_obs(
        state,
        voltage_observation=jnp.ones((10,), dtype=jnp.float32),
    )
    rows_a = observations[:24].reshape(3, 8)
    rows_b = observations[24:].reshape(3, 8)

    # Resource column 1 must retain each agent's configured controllable order:
    # gen, battery, heat pump for A; battery, heat pump, gen for B.
    np.testing.assert_allclose(
        rows_a[:, 1],
        np.asarray(
            [1.0 / 5.0, 4.0 / 20.0, 1.0],
            dtype=np.float32,
        ),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        rows_b[:, 1],
        np.asarray(
            [10.0 / 20.0, -1.0, 4.0 / 5.0],
            dtype=np.float32,
        ),
        rtol=1e-6,
    )


@struct.dataclass
class BlockVectorControl:
    """Test-only controllable block with variable-shape dynamic leaves."""

    coefficients: jax.Array
    action_dim: int = struct.field(pytree_node=False, default=1)
    discrete_action_bins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scale: float,
        default_action_type: str,
    ) -> "BlockVectorControl":
        del dt, episode_length, capacity_scale
        return cls(
            coefficients=jnp.asarray(config["coefficients"], dtype=jnp.float32),
            action_dim=int(config["action_dim"]),
            discrete_action_bins=int(config["discrete_action_bins"]),
            action_type=str(config.get("action_type", default_action_type)),
        )

    def metadata_values(self) -> tuple[float, float, float, float]:
        return 1.0, 1.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        maximum_component = (
            1.0 if self.action_type == "continuous" else self.discrete_action_bins - 1
        )
        maximum_power = (
            maximum_component
            * self.action_dim
            * float(np.sum(np.abs(np.asarray(self.coefficients)), dtype=np.float64))
        )
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(maximum_power),
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    def get_action_space(self) -> Box | MultiDiscrete:
        if self.action_type == "continuous":
            return Box(-1, 1, (self.action_dim,), dtype=jnp.float32)
        return MultiDiscrete((self.discrete_action_bins,) * self.action_dim)

    def initial_state_bounds(
        self,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        del self
        return (
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(-100.0, dtype=jnp.float32),
            jnp.asarray(100.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    def decode_action(self, raw_action: jax.Array) -> jax.Array:
        del self
        return jnp.asarray(raw_action, dtype=jnp.float32)

    def observe(
        self,
        global_state: Any,
        device_index: int,
        remaining_episode_fraction: Any,
        profile_values: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        del self, remaining_episode_fraction, profile_values
        return (
            jnp.asarray(
                global_state.stored_energy_kWh[device_index], dtype=jnp.float32
            ),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    def step(
        self,
        global_state: Any,
        raw_action: jax.Array,
        device_index: int,
        profile_values: Mapping[str, jax.Array],
    ) -> BlockStepResult:
        power = jnp.sum(raw_action, dtype=jnp.float32) * jnp.sum(
            self.coefficients, dtype=jnp.float32
        )
        next_soc = global_state.stored_energy_kWh[device_index] + power
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return BlockStepResult(
            next_phys_state=next_soc.astype(jnp.float32),
            net_load_contrib=power.astype(jnp.float32),
            actual_power=power.astype(jnp.float32),
            raw_cost=zero,
        )


_VECTOR_CONTROL_SPEC = DeviceSpec(
    type_name="vector_control",
    block_class=BlockVectorControl,
    controllable=True,
    state_field="stored_energy_kWh",
    constraints=(),
    type_code=6,
    q_over_p=0.2,
)


def test_heat_pumps_with_different_rc_parameters_share_one_batch_plan() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {**_heat_pump("heat_pump_a"), "c_th": 2.0, "r_th": 2.0},
                {**_heat_pump("heat_pump_b"), "c_th": 4.0, "r_th": 3.0},
            ],
        }
    ]

    env = _hems(configs)

    plans = env.device_plans_by_type["heat_pump"]
    assert len(plans) == 1
    np.testing.assert_array_equal(plans[0].device_indices, [0, 1])
    assert plans[0].batched_blocks.max_actual_power.shape == (2,)
    assert plans[0].batched_blocks.max_actual_power.dtype == jnp.float32
    np.testing.assert_allclose(
        plans[0].batched_blocks.max_actual_power,
        np.asarray([4.0, 4.0], dtype=np.float32),
        rtol=1e-6,
    )
    assert not np.isclose(*np.asarray(plans[0].batched_blocks.power_to_temperature))


@pytest.mark.parametrize(
    ("action_type", "action_dtype"),
    (("continuous", jnp.float32), ("discrete", jnp.int32)),
)
def test_exact_multidimensional_actions_split_plans_and_step(
    action_type: str,
    action_dtype: jnp.dtype,
):
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "vector_a",
                    "coefficients": [1.0, 2.0],
                    "action_dim": 2,
                },
                {
                    "type": "vector_control",
                    "device_name": "vector_b",
                    "coefficients": [3.0, 4.0],
                    "action_dim": 2,
                },
                {
                    "type": "vector_control",
                    "device_name": "vector_c",
                    "coefficients": [5.0],
                },
            ],
        }
    ]
    env = _hems(
        configs,
        action_type=action_type,
        device_specs=(*DEVICE_SPECS, _VECTOR_CONTROL_SPEC),
    )

    plans = env.device_plans_by_type["vector_control"]
    assert len(plans) == 2
    assert env.action_space("home").shape == (5,)
    assert env.agent_action_dims == (5,)
    np.testing.assert_array_equal(plans[0].device_indices, [0, 1])
    np.testing.assert_array_equal(plans[0].action_positions, [[0, 1], [2, 3]])
    assert plans[0].batched_blocks.coefficients.shape == (2, 2)
    np.testing.assert_array_equal(plans[1].device_indices, [2])
    np.testing.assert_array_equal(plans[1].action_positions, [[4]])
    assert plans[1].batched_blocks.coefficients.shape == (1, 1)

    state = _reset(env, stored_energy_kWh=0.0)
    policy_action = jnp.ones((5,), dtype=action_dtype)
    action_components = env.apply_actions(policy_action)
    assert action_components.shape == (5,)
    assert action_components.dtype == jnp.float32
    assert action_components[plans[0].action_positions].shape == (2, 2)
    assert action_components[plans[1].action_positions].shape == (1, 1)
    next_state, _ = _jitted_step(
        env,
        state,
        policy_action,
    )
    compiled_state, _ = jax.jit(
        lambda current_state, action: _jitted_step(env, current_state, action)
    )(
        state,
        policy_action,
    )
    np.testing.assert_allclose(
        next_state.stored_energy_kWh,
        np.asarray([6.0, 14.0, 5.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        compiled_state.stored_energy_kWh, next_state.stored_energy_kWh
    )


@struct.dataclass
class ReactiveProbeMeasurements(CopperPlateMeasurements):
    """Exact reactive-power vector observed at the network boundary."""

    q_kVAr: jax.Array  # float32 (A,)


@struct.dataclass
class ReactiveProbeNetwork:
    """Minimal typed network that exposes the received reactive power."""

    meter_to_bus: jax.Array  # int32 (A,)
    substation_import_limit_kW: float = struct.field(pytree_node=False, default=100.0)
    substation_export_limit_kW: float = struct.field(pytree_node=False, default=100.0)
    episode_length: int = struct.field(pytree_node=False, default=24)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def injection_component_abs_limit(self) -> np.float32:
        return np.float32(np.finfo(np.float32).max)

    @staticmethod
    def initial_solver_state() -> tuple:
        return ()

    @staticmethod
    def numeric_bounds(
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        bound = np.float32(max(aggregate_p_abs_kW, aggregate_q_abs_kVAr))
        return NetworkNumericBounds(
            substation_p_abs_kW=bound,
            substation_q_abs_kVAr=bound,
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )

    def solve_pf(
        self,
        p_kW: jax.Array,
        q_kVAr: jax.Array,
        *,
        solver_state=None,
    ) -> PowerFlowOutput:
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, int(self.meter_to_bus.shape[0])
        )
        reactive_power_kVAr = jnp.sum(q_kVAr, dtype=jnp.float32)
        return PowerFlowOutput(
            solver_state=(),
            # The probe deliberately routes Q into this visible scalar so the
            # full environment step proves which typed vector reached it.
            substation_p_kW=reactive_power_kVAr,
            substation_q_kVAr=reactive_power_kVAr,
            status=SolverStatus(
                converged=jnp.asarray(True, dtype=jnp.bool_),
                residual=jnp.asarray(0.0, dtype=jnp.float32),
                iterations=jnp.asarray(0, dtype=jnp.int32),
            ),
            measurements=ReactiveProbeMeasurements(q_kVAr=q_kVAr),
        )


_HIGH_Q_SPECS = tuple(
    replace(spec, q_over_p=0.75) if spec.type_name == "battery" else spec
    for spec in DEVICE_SPECS
)


def test_custom_q_over_p_reaches_typed_network_boundary():
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]
    network = ReactiveProbeNetwork(meter_to_bus=jnp.asarray([0], dtype=jnp.int32))
    env = _hems_class(_HIGH_Q_SPECS)(
        agent_configs=configs,
        hours=24,
        dt=1.0,
        environment_parameters=_params(capacity_scale=1.0),
        episode_provider=_provider_for(configs),
        network=network,
    )
    np.testing.assert_allclose(
        env.device_q_over_p,
        np.asarray([0.75], dtype=np.float32),
    )

    state = _reset(env, stored_energy_kWh=5.0)
    next_state, _ = _jitted_step(
        env,
        state,
        jnp.ones((1,), dtype=jnp.float32),
    )
    # The battery consumes 5 kW, so Q/P=0.75 sends float32 (A,) = [3.75].
    assert float(next_state.substation_p_kW) == pytest.approx(3.75)
