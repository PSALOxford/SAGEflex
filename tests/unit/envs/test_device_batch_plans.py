"""Focused tests for the explicit typed-device execution protocol."""

from dataclasses import dataclass, replace
from typing import Any, Mapping

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs.device_catalog import ConstraintSpec, DeviceSpec
from sageflex.envs.distnet_env import DistNetEnv, EnvParams as DistNetParams
from sageflex.envs.env_blocks import BlockStepResult
from sageflex.envs.environment_definition import DEFAULT_ENVIRONMENT_DEFINITION
from sageflex.envs.hems import HEMS
from sageflex.jaxmarl_util.spaces import Box

from ._info_schema import assert_standard_info_schema
from .test_env_base import _episode_step, _params, _provider_for


def _battery(
    device_name: str,
    *,
    capacity: float = 20.0,
    end_soc_target: float = 5.0,
    nonlinear_eff_mode: bool = False,
    sim_real: str = "real",
) -> dict[str, Any]:
    return {
        "type": "battery",
        "device_name": device_name,
        "capacity": capacity,
        "end_soc_target": end_soc_target,
        "max_power": 5.0,
        "nonlinear_eff_mode": nonlinear_eff_mode,
        "sim_real": sim_real,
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
    capacity_scaler: float = 1.0,
    environment_definition=DEFAULT_ENVIRONMENT_DEFINITION,
) -> HEMS:
    episode_length = int(round(hours / dt))
    return HEMS(
        agent_configs=agent_configs,
        hours=hours,
        dt=dt,
        env_params=_params(capacity_scaler=capacity_scaler),
        episode_provider=_provider_for(
            agent_configs,
            episode_length=episode_length,
        ),
        environment_definition=environment_definition,
    )


def _reset(env: HEMS, *, soc: float | None = None):
    _, state = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    if soc is not None:
        state = state.replace(
            soc=jnp.full((env.num_devices,), soc, dtype=jnp.float32)
        )
    return state


def _jitted_step(env: HEMS, state, action: jax.Array):
    return env.step_env(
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
        ("demand", [1], []),
        ("solar", [3], []),
        ("battery", [2], [1]),
        ("heat_pump", [4], [2]),
        ("gen", [0], [0]),
    )
    assert tuple(plan.spec.type_name for plan in env.device_batch_plans) == tuple(
        item[0] for item in expected
    )
    for plan, (_, device_indices, control_positions) in zip(
        env.device_batch_plans,
        expected,
    ):
        assert plan.device_indices.dtype == jnp.int32
        assert plan.device_indices.ndim == 1
        assert plan.control_positions.dtype == jnp.int32
        assert plan.control_positions.ndim == 1
        np.testing.assert_array_equal(plan.device_indices, device_indices)
        np.testing.assert_array_equal(
            plan.control_positions,
            control_positions,
        )


@pytest.mark.parametrize(
    ("variant", "initial_soc", "expected_soc"),
    [
        (
            {"nonlinear_eff_mode": True},
            5.0,
            np.asarray([9.75, 9.75, 9.5], dtype=np.float32),
        ),
        (
            {"sim_real": "virtual"},
            9.0,
            np.asarray([10.0, 10.0, 13.75], dtype=np.float32),
        ),
    ],
    ids=("nonlinear-efficiency", "simulation-mode"),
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

    state = _reset(env, soc=initial_soc)
    _, next_state, _, _, _ = _jitted_step(
        env,
        state,
        jnp.ones((3,), dtype=jnp.float32),
    )
    np.testing.assert_allclose(next_state.soc, expected_soc, rtol=1e-6)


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
    env = _hems(configs, hours=24, dt=0.25, capacity_scaler=2.0)
    block = env.all_device_instances[0]

    assert env.episode_length == 96
    assert float(block.episode_length) == pytest.approx(96.0)
    assert float(block.battery_capacity) == pytest.approx(20.0)
    assert float(block.end_soc_target) == pytest.approx(10.0)
    state_arrays = env._default_init_state_arrays(perturb=False)
    soc_position = env.physical_state_fields.index("soc")
    assert float(state_arrays[soc_position][0]) == pytest.approx(10.0)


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
        capacity_scaler: float,
        default_action_type: str,
    ) -> "BlockFixedLoad":
        del dt, episode_length, capacity_scaler, default_action_type
        return cls(power_kW=float(config["power_kW"]))

    def metadata_values(self) -> tuple[float, float, float, float]:
        return self.power_kW, 0.0, 0.0, 1.0

    @staticmethod
    def step_batch(
        blocks: tuple["BlockFixedLoad", ...],
        global_state: Any,
        device_indices: jax.Array,
    ) -> jax.Array:
        del global_state
        # Device indices define the exact passive batch shape; each block owns
        # one immutable scalar load and returns positive net demand in kW.
        assert len(blocks) == device_indices.shape[0]
        return jnp.asarray(
            [block.power_kW for block in blocks],
            dtype=jnp.float32,
        )


_FIXED_LOAD_SPEC = DeviceSpec(
    type_name="fixed_load",
    block_cls=BlockFixedLoad,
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
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=(*DEFAULT_ENVIRONMENT_DEFINITION.device_specs, _FIXED_LOAD_SPEC),
    )
    env = _hems(configs, environment_definition=definition)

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

    state = _reset(env, soc=5.0)
    _, next_state, _, _, infos = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    assert float(next_state.substation_power) == pytest.approx(5.0)
    np.testing.assert_allclose(
        infos["original"]["agent_costs_GBP"],
        np.asarray([1.0], dtype=np.float32),
    )


def test_catalog_rejects_different_constraints_with_the_same_raw_name():
    battery_spec = next(
        spec
        for spec in DEFAULT_ENVIRONMENT_DEFINITION.device_specs
        if spec.type_name == "battery"
    )
    conflicting_constraint = ConstraintSpec(
        name="conflicting_constraint",
        raw_name="soc_step_kWh",
        raw_margin_result_field="raw_soc_margin",
        normalised_margin_result_field="normalised_soc_margin",
    )
    conflicting_battery_spec = replace(
        battery_spec,
        constraints=(*battery_spec.constraints, conflicting_constraint),
    )
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=tuple(
            conflicting_battery_spec if spec.type_name == "battery" else spec
            for spec in DEFAULT_ENVIRONMENT_DEFINITION.device_specs
        ),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]

    with pytest.raises(ValueError, match="share raw_name 'soc_step_kWh'"):
        _hems(configs, environment_definition=definition)


@pytest.mark.parametrize(
    ("constraint_name", "raw_name", "message"),
    [
        (
            "substation",
            "local_substation_kWh",
            "Agent and global constraint names must be disjoint",
        ),
        (
            "local_substation",
            "substation_kW",
            "Agent and global raw constraint names must be disjoint",
        ),
    ],
)
def test_agent_and_global_constraint_names_must_be_disjoint(
    constraint_name: str,
    raw_name: str,
    message: str,
):
    conflicting_constraint = ConstraintSpec(
        name=constraint_name,
        raw_name=raw_name,
        raw_margin_result_field="raw_soc_margin",
        normalised_margin_result_field="normalised_soc_margin",
    )
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=tuple(
            replace(
                spec,
                constraints=(*spec.constraints, conflicting_constraint),
            )
            if spec.type_name == "battery"
            else spec
            for spec in DEFAULT_ENVIRONMENT_DEFINITION.device_specs
        ),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]

    with pytest.raises(ValueError, match=message):
        _hems(configs, environment_definition=definition)


def test_catalog_requires_an_explicit_device_spec_tuple():
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=list(DEFAULT_ENVIRONMENT_DEFINITION.device_specs),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]

    with pytest.raises(TypeError, match="must be an explicit tuple"):
        _hems(configs, environment_definition=definition)


def test_catalog_subset_keeps_the_standard_state_shape():
    generator_spec = next(
        spec
        for spec in DEFAULT_ENVIRONMENT_DEFINITION.device_specs
        if spec.type_name == "gen"
    )
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=(generator_spec,),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_generator("generator")],
        }
    ]
    env = _hems(configs, environment_definition=definition)
    state = _reset(env)

    assert env.physical_state_fields == (
        "soc",
        "indoor_temp",
        "gen_p_prev",
    )
    assert state.soc.shape == (1,)
    assert state.indoor_temp.shape == (1,)
    assert state.gen_p_prev.shape == (1,)

    _, next_state, _, _, _ = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    assert next_state.soc.shape == (1,)
    assert next_state.indoor_temp.shape == (1,)
    assert next_state.gen_p_prev.shape == (1,)


def test_standard_transition_rejects_an_unknown_physical_state_field():
    battery_spec = next(
        spec
        for spec in DEFAULT_ENVIRONMENT_DEFINITION.device_specs
        if spec.type_name == "battery"
    )
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=(replace(battery_spec, state_field="custom_energy"),),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]

    with pytest.raises(ValueError, match="Put additional experiment state"):
        _hems(configs, environment_definition=definition)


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
        soc=jnp.asarray([0.0, 19.5, 0.0], dtype=jnp.float32),
        indoor_temp=jnp.asarray([0.0, 0.0, 10.0], dtype=jnp.float32),
        gen_p_prev=jnp.zeros((3,), dtype=jnp.float32),
    )
    actions = {"home": jnp.asarray([1.0, 1.0, -1.0], dtype=jnp.float32)}

    device_step = env._step_devices(state, actions)
    metrics = env._aggregate_agent_step(state, device_step.buffers)
    action_batch = env._agent_actions_to_device_actions(actions)
    legacy_fields = {
        "soc_step": ("raw_soc_vio", "normalised_soc_vio"),
        "soc_end": ("raw_end_soc_vio", "normalised_end_soc_vio"),
        "temp_step": ("raw_temp_vio", "normalised_temp_vio"),
        "temp_end": ("raw_end_temp_vio", "normalised_end_temp_vio"),
        "gen_ramp": ("raw_ramp_vio", "normalised_ramp_vio"),
    }
    # Reconstruct the pre-Phase-0 (D, K) buffers from the retained block
    # violation fields, independently of the new signed-margin path.
    legacy_raw = jnp.zeros(
        (env.num_devices, env.num_agent_constraints), dtype=jnp.float32
    )
    legacy_normalised = jnp.zeros_like(legacy_raw)
    for plan in env.controllable_device_batch_plans:
        result = jax.vmap(plan.spec.block_cls.step, in_axes=(0, None, None, 0))(
            plan.batched_blocks,
            state,
            action_batch,
            plan.device_indices,
        )
        for constraint in plan.spec.constraints:
            raw_field, normalised_field = legacy_fields[constraint.name]
            column = env.constraint_index[constraint.name]
            legacy_raw = legacy_raw.at[plan.device_indices, column].set(
                jnp.ravel(jnp.asarray(getattr(result, raw_field), dtype=jnp.float32))
            )
            legacy_normalised = legacy_normalised.at[
                plan.device_indices, column
            ].set(
                jnp.ravel(
                    jnp.asarray(getattr(result, normalised_field), dtype=jnp.float32)
                )
            )

    legacy_agent_raw = jnp.zeros(
        (env.num_agents, env.num_agent_constraints), dtype=jnp.float32
    ).at[env.device_to_agent].add(legacy_raw)
    legacy_agent_normalised = jnp.zeros_like(legacy_agent_raw).at[
        env.device_to_agent
    ].add(legacy_normalised)

    assert env.num_agent_constraints == 5
    assert device_step.buffers.raw_constraints.shape == (3, 5)
    assert device_step.buffers.raw_constraints.dtype == jnp.float32
    assert device_step.buffers.normalised_constraints.shape == (3, 5)
    assert device_step.buffers.normalised_constraints.dtype == jnp.float32
    assert metrics.raw_constraints.shape == (1, 5)
    assert metrics.normalised_constraints.shape == (1, 5)
    np.testing.assert_allclose(device_step.buffers.raw_constraints, legacy_raw)
    np.testing.assert_allclose(
        device_step.buffers.normalised_constraints,
        legacy_normalised,
    )
    np.testing.assert_allclose(metrics.raw_constraints, legacy_agent_raw)
    np.testing.assert_allclose(
        metrics.normalised_constraints,
        legacy_agent_normalised,
    )

    _, next_state, rewards, _, infos = _jitted_step(
        env,
        state,
        actions["home"],
    )
    assert set(infos["normalised"]["agent_constraints"]) == {
        "soc_step",
        "soc_end",
        "temp_step",
        "temp_end",
        "gen_ramp",
    }
    assert set(infos["original"]["agent_constraints"]) == {
        "soc_step_kWh",
        "soc_end_kWh",
        "temp_step_degC",
        "temp_end_degC",
        "gen_ramp_kW",
    }
    for constraint_index, constraint in enumerate(env.agent_constraint_specs):
        np.testing.assert_allclose(
            infos["original"]["agent_constraints"][constraint.raw_name],
            legacy_agent_raw[:, constraint_index],
        )
        np.testing.assert_allclose(
            infos["normalised"]["agent_constraints"][constraint.name],
            legacy_agent_normalised[:, constraint_index],
            rtol=1e-6,
            atol=1e-7,
        )
    for state_field, expected_values in device_step.state_updates.items():
        np.testing.assert_allclose(getattr(next_state, state_field), expected_values)
    expected_rewards = -metrics.raw_cost / env.mean_power_scale * 0.2
    np.testing.assert_allclose(rewards["home"], expected_rewards[0])
    assert_standard_info_schema(env, infos)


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

    device_actions = env._agent_actions_to_device_actions(actions)
    assert device_actions.shape == (10, 1)
    assert device_actions.dtype == jnp.float32
    np.testing.assert_allclose(
        device_actions[:, 0],
        np.asarray(
            [0.0, 0.11, 0.0, 0.22, 0.33, 0.44, 0.0, 0.55, 0.66, 0.0],
            dtype=np.float32,
        ),
    )

    state = _reset(env).replace(
        soc=jnp.zeros((10,), dtype=jnp.float32).at[3].set(4.0).at[5].set(10.0),
        indoor_temp=(
            jnp.zeros((10,), dtype=jnp.float32).at[4].set(21.0).at[7].set(19.0)
        ),
        gen_p_prev=(
            jnp.zeros((10,), dtype=jnp.float32).at[1].set(1.0).at[8].set(4.0)
        ),
    )
    observations = env.get_obs(
        state,
        voltage_obs=jnp.ones((10,), dtype=jnp.float32),
    )
    rows_a = observations["home_a"].reshape(3, 8)
    rows_b = observations["home_b"].reshape(3, 8)

    # Resource column 1 must retain each agent's configured controllable order:
    # gen, battery, heat pump for A; battery, heat pump, gen for B.
    np.testing.assert_allclose(
        rows_a[:, 1],
        np.asarray(
            [1.0 / (5.0 + 1e-5), 4.0 / (20.0 + 1e-5), 1.0 / (1.0 + 1e-5)],
            dtype=np.float32,
        ),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        rows_b[:, 1],
        np.asarray(
            [10.0 / (20.0 + 1e-5), -1.0 / (1.0 + 1e-5), 4.0 / (5.0 + 1e-5)],
            dtype=np.float32,
        ),
        rtol=1e-6,
    )


@struct.dataclass
class BlockVectorControl:
    """Test-only controllable block with variable-shape dynamic leaves."""

    coefficients: jax.Array

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> "BlockVectorControl":
        del dt, episode_length, capacity_scaler, default_action_type
        return cls(
            coefficients=jnp.asarray(config["coefficients"], dtype=jnp.float32)
        )

    def metadata_values(self) -> tuple[float, float, float, float]:
        return 1.0, 1.0, 0.0, 1.0

    def get_action_space(self) -> Box:
        return Box(-1, 1, (1,))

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
        device_idx: int,
        remaining_steps: Any,
    ) -> tuple[jax.Array, jax.Array]:
        del self, remaining_steps
        return (
            jnp.asarray(global_state.soc[device_idx], dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    def step(
        self,
        global_state: Any,
        global_action: jax.Array,
        device_idx: int,
    ) -> BlockStepResult:
        power = (
            jnp.ravel(global_action[device_idx])[0]
            * jnp.sum(self.coefficients, dtype=jnp.float32)
        )
        next_soc = global_state.soc[device_idx] + power
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return BlockStepResult(
            next_phys_state=next_soc.astype(jnp.float32),
            reward=zero,
            net_load_contrib=power.astype(jnp.float32),
            actual_power=power.astype(jnp.float32),
            raw_cost=zero,
        )


_VECTOR_CONTROL_SPEC = DeviceSpec(
    type_name="vector_control",
    block_cls=BlockVectorControl,
    controllable=True,
    state_field="soc",
    constraints=(),
    type_code=6,
    q_over_p=0.2,
)


def test_dynamic_leaf_shapes_split_controllable_plans_and_step():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "vector_a",
                    "coefficients": [1.0, 2.0],
                },
                {
                    "type": "vector_control",
                    "device_name": "vector_b",
                    "coefficients": [3.0, 4.0],
                },
                {
                    "type": "vector_control",
                    "device_name": "vector_c",
                    "coefficients": [5.0],
                },
            ],
        }
    ]
    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=(
            *DEFAULT_ENVIRONMENT_DEFINITION.device_specs,
            _VECTOR_CONTROL_SPEC,
        ),
    )
    env = _hems(configs, environment_definition=definition)

    plans = env.device_plans_by_type["vector_control"]
    assert len(plans) == 2
    np.testing.assert_array_equal(plans[0].device_indices, [0, 1])
    assert plans[0].batched_blocks.coefficients.shape == (2, 2)
    np.testing.assert_array_equal(plans[1].device_indices, [2])
    assert plans[1].batched_blocks.coefficients.shape == (1, 1)

    state = _reset(env, soc=0.0)
    _, next_state, _, _, _ = _jitted_step(
        env,
        state,
        jnp.ones((3,), dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        next_state.soc,
        np.asarray([3.0, 7.0, 5.0], dtype=np.float32),
    )


@dataclass(frozen=True, slots=True)
class BlockPlainControl:
    """Intentionally unregistered controllable class for validation testing."""

    gain: float

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scaler: float,
        default_action_type: str,
    ) -> "BlockPlainControl":
        del dt, episode_length, capacity_scaler, default_action_type
        return cls(gain=float(config.get("gain", 1.0)))

    def metadata_values(self) -> tuple[float, float, float, float]:
        return 1.0, 1.0, 0.0, 1.0

    def get_action_space(self) -> Box:
        return Box(-1, 1, (1,))


_PLAIN_CONTROL_SPEC = DeviceSpec(
    type_name="plain_control",
    block_cls=BlockPlainControl,
    controllable=True,
    state_field="soc",
    constraints=(),
    type_code=7,
    q_over_p=0.2,
)


def test_plain_controllable_dataclass_requires_registered_jax_pytree():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "plain_control",
                    "device_name": "plain",
                    "gain": 1.0,
                }
            ],
        }
    ]

    definition = replace(
        DEFAULT_ENVIRONMENT_DEFINITION,
        device_specs=(
            *DEFAULT_ENVIRONMENT_DEFINITION.device_specs,
            _PLAIN_CONTROL_SPEC,
        ),
    )
    with pytest.raises(TypeError) as error:
        _hems(configs, environment_definition=definition)
    message = str(error.value)
    assert "plain_control" in message
    assert "registered JAX PyTree" in message


@struct.dataclass
class BlockImaginaryProbeNetwork:
    """Network double that exposes received reactive power in the state."""

    agent_net_indices: jax.Array
    non_zero_idx: jax.Array
    num_devices: int = struct.field(pytree_node=False)

    @classmethod
    def create(cls, *, num_devices: int) -> "BlockImaginaryProbeNetwork":
        return cls(
            agent_net_indices=jnp.arange(num_devices, dtype=jnp.int32),
            non_zero_idx=jnp.arange(3, dtype=jnp.int32),
            num_devices=num_devices,
        )

    def step(
        self,
        state: Any,
        device_loads_va: jax.Array,
        pf_method: str | None = None,
    ) -> BlockStepResult:
        del state, pf_method
        reactive_power_kvar = (
            jnp.imag(device_loads_va).sum(dtype=jnp.float32) / 1000.0
        )
        voltage = jnp.ones((3,), dtype=jnp.float32)
        local_voltage = jnp.ones((self.num_devices,), dtype=jnp.float32)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return BlockStepResult(
            next_phys_state=(voltage, voltage, local_voltage),
            reward=zero,
            net_load_contrib=reactive_power_kvar.astype(jnp.float32),
            actual_power=zero,
            raw_voltage_vio=zero,
            normalised_voltage_vio=zero,
        )


_HIGH_Q_SPECS = tuple(
    replace(spec, q_over_p=0.75) if spec.type_name == "battery" else spec
    for spec in DEFAULT_ENVIRONMENT_DEFINITION.device_specs
)


class ReactiveProbeDistNet(DistNetEnv):
    """Distribution environment with deterministic network-input inspection."""

    def _network_definition(
        self,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: DistNetParams,
    ) -> tuple[type[BlockImaginaryProbeNetwork], dict[str, int]]:
        del network_name, network_seed, hours, dt, env_params
        return BlockImaginaryProbeNetwork, {"num_devices": len(self.device_configs)}


def test_custom_q_over_p_reaches_distribution_network_complex_input():
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]
    env = ReactiveProbeDistNet(
        agent_configs=configs,
        hours=24,
        dt=1.0,
        env_params=DistNetParams(capacity_scaler=1.0),
        episode_provider=_provider_for(configs),
        environment_definition=replace(
            DEFAULT_ENVIRONMENT_DEFINITION,
            device_specs=_HIGH_Q_SPECS,
        ),
    )
    np.testing.assert_allclose(
        env.device_q_over_p,
        np.asarray([0.75], dtype=np.float32),
    )

    state = _reset(env, soc=5.0)
    _, next_state, _, _, _ = _jitted_step(
        env,
        state,
        jnp.ones((1,), dtype=jnp.float32),
    )
    # The battery consumes 5 kW, so Q/P=0.75 sends 3.75 kvar to the probe.
    assert float(next_state.substation_power) == pytest.approx(3.75)
