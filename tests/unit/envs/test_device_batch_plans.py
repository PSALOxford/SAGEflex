"""Focused tests for the explicit typed-device execution protocol."""

from dataclasses import dataclass, replace
from typing import Any, Mapping

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import ConstraintNumericBounds, DeviceNumericBounds
from sageflex.envs.device_catalog import DEVICE_SPECS, ConstraintSpec, DeviceSpec
from sageflex.envs.env_blocks import BlockStepResult
from sageflex.envs.hems import HEMS
from sageflex.envs.tools.logic import DEFAULT_ENV_LOGIC
from sageflex.envs.networks import (
    CopperPlateMeasurements,
    NetworkNumericBounds,
    NetworkStep,
    SolverStatus,
    StatelessNetworkState,
)
from sageflex.envs.tools.network_validation import validate_meter_injections
from sageflex.jaxmarl_util.spaces import Box, MultiDiscrete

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
    env_logic=DEFAULT_ENV_LOGIC,
) -> HEMS:
    episode_length = int(round(hours / dt))
    profile_device_specs = (
        env_logic.device_specs
        if isinstance(env_logic.device_specs, tuple)
        else DEVICE_SPECS
    )
    return HEMS(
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
        env_logic=env_logic,
    )


def _reset(env: HEMS, *, soc: float | None = None):
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    if soc is not None:
        state = state.replace(
            soc=jnp.full((env.num_devices,), soc, dtype=jnp.float32)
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

    state = _reset(env, soc=initial_soc)
    next_state, _ = _jitted_step(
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
    env = _hems(configs, hours=24, dt=0.25, capacity_scale=2.0)
    block = env.all_device_instances[0]

    assert env.episode_length == 96
    assert float(block.episode_length) == pytest.approx(96.0)
    assert float(block.battery_capacity) == pytest.approx(20.0)
    assert float(block.end_soc_target) == pytest.approx(10.0)
    state_arrays = env._default_init_state_arrays(
        use_random_perturbation=False
    )
    soc_position = env.physical_state_fields.index("soc")
    assert float(state_arrays[soc_position][0]) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("device", "error_type", "message"),
    (
        ({**_battery("battery"), "capacity": 0.0}, ValueError, "capacity"),
        ({**_battery("battery"), "max_power": 0.0}, ValueError, "max_power"),
        ({**_battery("battery"), "end_soc_target": -1.0}, ValueError, "end_soc_target"),
        ({**_battery("battery"), "end_soc_target": 21.0}, ValueError, "end_soc_target"),
        ({**_battery("battery"), "charge_eff": 0.0}, ValueError, "charge_eff"),
        ({**_battery("battery"), "charge_eff": 1.1}, ValueError, "charge_eff"),
        (
            {**_battery("battery"), "use_nonlinear_efficiency": "False"},
            TypeError,
            "use_nonlinear_efficiency",
        ),
        ({**_battery("battery"), "k_chg": 0.0}, ValueError, "k_chg"),
        ({**_battery("battery"), "action_dim": 1.5}, ValueError, "action_dim"),
        ({**_battery("battery"), "action_dim": "1"}, ValueError, "action_dim"),
        ({**_battery("battery"), "action_dim": True}, ValueError, "action_dim"),
        ({**_generator("generator"), "p_max": 0.0}, ValueError, "p_max"),
        (
            {**_generator("generator"), "p_min": 5.0, "p_max": 5.0},
            ValueError,
            "p_min < p_max",
        ),
        (
            {**_generator("generator"), "ramp_up": 0.0, "ramp_down": 0.0},
            ValueError,
            "cannot both be zero",
        ),
        (
            {**_generator("generator"), "ramp_up": "0.5"},
            TypeError,
            "ramp_up",
        ),
        ({**_heat_pump("hp"), "c_th": 0.0}, ValueError, "c_th"),
        ({**_heat_pump("hp"), "r_th": 0.0}, ValueError, "r_th"),
        ({**_heat_pump("hp"), "p_rated": 0.0}, ValueError, "p_rated"),
        ({**_heat_pump("hp"), "cop": 0.0}, ValueError, "cop"),
        ({**_heat_pump("hp"), "deadband": 0.0}, ValueError, "deadband"),
    ),
)
def test_builtin_device_configs_reject_invalid_physics(
    device: dict[str, Any],
    error_type: type[Exception],
    message: str,
) -> None:
    configs = [{"agent_name": "home", "devices": [device]}]

    with pytest.raises(error_type, match=message):
        _hems(configs)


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
    state = _reset(env, soc=0.0)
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
        jnp.all(
            jnp.isfinite(
                time_step.constraints.normalised_agent_margins["soc_end"]
            )
        )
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


class BlockIntegerFixedLoad(BlockFixedLoad):
    """Invalid passive block used to prove result coercion is forbidden."""

    @staticmethod
    def step_batch(
        blocks: tuple["BlockIntegerFixedLoad", ...],
        global_state: Any,
        device_indices: jax.Array,
        profile_values: Mapping[str, jax.Array],
    ) -> jax.Array:
        del blocks, global_state, profile_values
        return jnp.ones(device_indices.shape, dtype=jnp.int32)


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
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(*DEFAULT_ENV_LOGIC.device_specs, _FIXED_LOAD_SPEC),
    )
    env = _hems(configs, env_logic=logic)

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
    next_state, time_step = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    assert float(next_state.substation_power) == pytest.approx(5.0)
    np.testing.assert_allclose(
        time_step.costs.raw_agent,
        np.asarray([1.0], dtype=np.float32),
    )


def test_custom_passive_net_load_bound_is_aggregated_without_core_changes() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery("battery"),
                {
                    "type": "fixed_load",
                    "device_name": "large_fixed_load",
                    "power_kW": 100.0,
                },
            ],
        }
    ]
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(*DEFAULT_ENV_LOGIC.device_specs, _FIXED_LOAD_SPEC),
    )
    provider = _provider_for(configs, device_specs=logic.device_specs)
    provider.passive_net_max_abs_by_agent = np.zeros((1,), dtype=np.float32)
    provider.tariff_max_abs_by_agent = np.asarray(
        [1.0e37], dtype=np.float32
    )

    with pytest.raises(ValueError, match="local plus energy cost"):
        HEMS(
            agent_configs=configs,
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=provider,
            env_logic=logic,
        )


@pytest.mark.parametrize(
    ("change", "message"),
    (
        ({"state_field": "soc"}, "cannot define state_field"),
        (
            {
                "constraints": (
                    ConstraintSpec(
                        name="passive_limit",
                        raw_name="passive_limit_kW",
                        raw_margin_field="raw_ramp_margin",
                        normalised_margin_field=(
                            "normalised_ramp_margin"
                        ),
                    ),
                )
            },
            "cannot define constraints",
        ),
    ),
)
def test_device_spec_rejects_passive_state_and_constraint_contracts(
    change: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_FIXED_LOAD_SPEC, **change)


@pytest.mark.parametrize(
    ("change", "error_type"),
    (
        ({"controllable": 1}, TypeError),
        ({"type_code": True}, TypeError),
        ({"type_code": 1.5}, TypeError),
        ({"type_code": -1}, ValueError),
        ({"type_code": 2**40}, ValueError),
        ({"q_over_p": True}, TypeError),
        ({"q_over_p": float("nan")}, ValueError),
        ({"q_over_p": 1.0e39}, ValueError),
        ({"constraints": []}, TypeError),
    ),
)
def test_device_spec_rejects_ambiguous_extension_metadata(
    change: dict[str, Any],
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        replace(_FIXED_LOAD_SPEC, **change)


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    (
        ("name", " ", ValueError),
        ("raw_name", " padded ", ValueError),
        ("raw_margin_field", "", ValueError),
        ("terminal", 1, TypeError),
    ),
)
def test_constraint_spec_rejects_ambiguous_extension_metadata(
    field: str,
    value: object,
    error_type: type[Exception],
) -> None:
    values = {
        "name": "limit",
        "raw_name": "limit_kW",
        "raw_margin_field": "raw_ramp_margin",
        "normalised_margin_field": "normalised_ramp_margin",
        "terminal": False,
    }
    values[field] = value
    with pytest.raises(error_type):
        ConstraintSpec(**values)


@pytest.mark.parametrize("duplicate_field", ("name", "raw_name"))
def test_device_spec_rejects_duplicate_local_constraint_names(
    duplicate_field: str,
) -> None:
    first = ConstraintSpec(
        name="first",
        raw_name="first_kW",
        raw_margin_field="raw_ramp_margin",
        normalised_margin_field="normalised_ramp_margin",
    )
    second_values = {
        "name": "second",
        "raw_name": "second_kW",
        "raw_margin_field": "raw_soc_margin",
        "normalised_margin_field": "normalised_soc_margin",
    }
    second_values[duplicate_field] = getattr(first, duplicate_field)
    second = ConstraintSpec(**second_values)

    with pytest.raises(ValueError, match="must be unique"):
        replace(_FIXED_LOAD_SPEC, controllable=True, state_field="soc", constraints=(first, second))


def test_passive_batch_result_requires_exact_float32_vector() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery("battery"),
                {
                    "type": "fixed_load",
                    "device_name": "fixed",
                    "power_kW": 2.0,
                },
            ],
        }
    ]
    invalid_spec = replace(
        _FIXED_LOAD_SPEC,
        block_class=BlockIntegerFixedLoad,
    )
    env = _hems(
        configs,
        env_logic=replace(
            DEFAULT_ENV_LOGIC,
            device_specs=(*DEFAULT_ENV_LOGIC.device_specs, invalid_spec),
        ),
    )
    state = _reset(env, soc=5.0)

    with pytest.raises(ValueError, match="must be float32 with shape"):
        _jitted_step(env, state, jnp.zeros((1,), dtype=jnp.float32))


def test_catalog_rejects_different_constraints_with_the_same_raw_name():
    battery_spec = next(
        spec
        for spec in DEFAULT_ENV_LOGIC.device_specs
        if spec.type_name == "battery"
    )
    conflicting_constraint = ConstraintSpec(
        name="conflicting_constraint",
        raw_name="soc_step_kWh",
        raw_margin_field="raw_soc_margin",
        normalised_margin_field="normalised_soc_margin",
    )
    with pytest.raises(ValueError, match="raw constraint names must be unique"):
        replace(
            battery_spec,
            constraints=(*battery_spec.constraints, conflicting_constraint),
        )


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
        raw_margin_field="raw_soc_margin",
        normalised_margin_field="normalised_soc_margin",
    )
    env = object.__new__(HEMS)
    env.agent_constraint_specs = (conflicting_constraint,)
    env.global_constraint_names = ["substation"]
    env.global_constraint_raw_names = {"substation": "substation_kW"}
    with pytest.raises(ValueError, match=message):
        env._validate_constraint_interface()


def test_catalog_requires_an_explicit_device_spec_tuple():
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=list(DEFAULT_ENV_LOGIC.device_specs),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]

    with pytest.raises(TypeError, match="must be an explicit tuple"):
        _hems(configs, env_logic=logic)


def test_catalog_subset_keeps_the_standard_state_shape():
    generator_spec = next(
        spec
        for spec in DEFAULT_ENV_LOGIC.device_specs
        if spec.type_name == "gen"
    )
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(generator_spec,),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_generator("generator")],
        }
    ]
    env = _hems(configs, env_logic=logic)
    state = _reset(env)

    assert env.physical_state_fields == (
        "soc",
        "indoor_temp",
        "previous_generator_power",
    )
    assert state.soc.shape == (1,)
    assert state.indoor_temp.shape == (1,)
    assert state.previous_generator_power.shape == (1,)

    next_state, _ = _jitted_step(
        env,
        state,
        jnp.zeros((1,), dtype=jnp.float32),
    )
    assert next_state.soc.shape == (1,)
    assert next_state.indoor_temp.shape == (1,)
    assert next_state.previous_generator_power.shape == (1,)


def test_standard_transition_rejects_an_unknown_physical_state_field():
    battery_spec = next(
        spec
        for spec in DEFAULT_ENV_LOGIC.device_specs
        if spec.type_name == "battery"
    )
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(replace(battery_spec, state_field="custom_energy"),),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]

    with pytest.raises(ValueError, match="Put additional experiment state"):
        _hems(configs, env_logic=logic)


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
        previous_generator_power=jnp.zeros((3,), dtype=jnp.float32),
    )
    actions = {"home": jnp.asarray([1.0, 1.0, -1.0], dtype=jnp.float32)}

    device_step = env._step_devices(state, actions)
    metrics = env._aggregate_agent_metrics(state, device_step.buffers)
    action_components = env._agent_actions_to_control_components(actions)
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
            env._batch_profile_values(state, plan),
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
            legacy_normalised = legacy_normalised.at[
                plan.device_indices, column
            ].set(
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
    for state_field, expected_values in device_step.state_updates.items():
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

    action_components = env._agent_actions_to_control_components(actions)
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
        soc=jnp.zeros((10,), dtype=jnp.float32).at[3].set(4.0).at[5].set(10.0),
        indoor_temp=(
            jnp.zeros((10,), dtype=jnp.float32).at[4].set(21.0).at[7].set(19.0)
        ),
        previous_generator_power=(
            jnp.zeros((10,), dtype=jnp.float32).at[1].set(1.0).at[8].set(4.0)
        ),
    )
    observations = env._validated_observations(
        state,
        voltage_observation=jnp.ones((10,), dtype=jnp.float32),
    )
    rows_a = observations["home_a"].reshape(3, 8)
    rows_b = observations["home_b"].reshape(3, 8)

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
        maximum_power = maximum_component * self.action_dim * float(
            np.sum(np.abs(np.asarray(self.coefficients)), dtype=np.float64)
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
        remaining_steps: Any,
        profile_values: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        del self, remaining_steps, profile_values
        return (
            jnp.asarray(global_state.soc[device_index], dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    def step(
        self,
        global_state: Any,
        raw_action: jax.Array,
        device_index: int,
        profile_values: Mapping[str, jax.Array],
    ) -> BlockStepResult:
        del profile_values
        power = (
            jnp.sum(raw_action, dtype=jnp.float32)
            * jnp.sum(self.coefficients, dtype=jnp.float32)
        )
        next_soc = global_state.soc[device_index] + power
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return BlockStepResult(
            next_phys_state=next_soc.astype(jnp.float32),
            net_load_contrib=power.astype(jnp.float32),
            actual_power=power.astype(jnp.float32),
            raw_cost=zero,
        )


@struct.dataclass
class BlockIntegerControl(BlockVectorControl):
    """Invalid controllable block with one integer contract result."""

    def step(
        self,
        global_state: Any,
        raw_action: jax.Array,
        device_index: int,
        profile_values: Mapping[str, jax.Array],
    ) -> BlockStepResult:
        result = super().step(
            global_state,
            raw_action,
            device_index,
            profile_values,
        )
        return result.replace(actual_power=jnp.asarray(1, dtype=jnp.int32))


@struct.dataclass
class BlockIntegerObserveControl(BlockVectorControl):
    """Invalid custom block whose observation silently used to be cast."""

    def observe(
        self,
        global_state: Any,
        device_index: int,
        remaining_steps: Any,
        profile_values: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        resource, urgency = super().observe(
            global_state,
            device_index,
            remaining_steps,
            profile_values,
        )
        return jnp.asarray(resource, dtype=jnp.int32), urgency


@struct.dataclass
class BlockBadMetadataControl(BlockVectorControl):
    """Invalid custom block with a non-finite metadata contract."""

    def metadata_values(self) -> tuple[float, float, float, float]:
        return 1.0, float("nan"), 0.0, 1.0


@struct.dataclass
class BlockIntegerBoundsControl(BlockVectorControl):
    """Invalid custom block whose initial bounds use the wrong dtype."""

    def initial_state_bounds(
        self,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        values = jnp.asarray(0, dtype=jnp.int32)
        return values, values, values, values


@struct.dataclass
class BlockCostlyVectorControl(BlockVectorControl):
    """Custom device with a nonzero construction-time cost bound."""

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(1.0), np.float32(2.0e38), ()
        )


@struct.dataclass
class BlockFloat64NumericBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float64(1.0), np.float32(0.0), ()
        )


@struct.dataclass
class BlockVectorNumericBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.asarray([1.0], dtype=np.float32), np.float32(0.0), ()
        )


@struct.dataclass
class BlockNegativeNumericBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(-1.0), np.float32(0.0), ()
        )


@struct.dataclass
class BlockInfiniteNumericBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(np.inf), np.float32(0.0), ()
        )


@struct.dataclass
class BlockWrongNumericBoundsType(BlockVectorControl):
    def numeric_bounds(self):
        return np.float32(1.0), np.float32(0.0)


@struct.dataclass
class BlockMissingConstraintBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(1.0), np.float32(0.0), ()
        )


@struct.dataclass
class BlockMisnamedConstraintBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(1.0),
            np.float32(0.0),
            (
                ConstraintNumericBounds(
                    "wrong_name", np.float32(1.0), np.float32(1.0)
                ),
            ),
        )


@struct.dataclass
class BlockFloat64ConstraintBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(1.0),
            np.float32(0.0),
            (
                ConstraintNumericBounds(
                    "vector_limit", np.float64(1.0), np.float32(1.0)
                ),
            ),
        )


@struct.dataclass
class BlockNegativeConstraintBounds(BlockVectorControl):
    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            np.float32(1.0),
            np.float32(0.0),
            (
                ConstraintNumericBounds(
                    "vector_limit", np.float32(1.0), np.float32(-1.0)
                ),
            ),
        )


_VECTOR_CONTROL_SPEC = DeviceSpec(
    type_name="vector_control",
    block_class=BlockVectorControl,
    controllable=True,
    state_field="soc",
    constraints=(),
    type_code=6,
    q_over_p=0.2,
)


def test_custom_device_numeric_bounds_are_aggregated_without_core_changes() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "costly_a",
                    "coefficients": [1.0],
                },
                {
                    "type": "vector_control",
                    "device_name": "costly_b",
                    "coefficients": [1.0],
                },
            ],
        }
    ]
    costly_spec = replace(
        _VECTOR_CONTROL_SPEC,
        block_class=BlockCostlyVectorControl,
    )
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(*DEFAULT_ENV_LOGIC.device_specs, costly_spec),
    )

    with pytest.raises(ValueError, match="aggregated device-local cost"):
        _hems(configs, env_logic=logic)


@pytest.mark.parametrize(
    ("block_class", "error_type", "message"),
    (
        (BlockFloat64NumericBounds, TypeError, "float32 scalar"),
        (BlockVectorNumericBounds, TypeError, "float32 scalar"),
        (BlockNegativeNumericBounds, ValueError, "non-negative"),
        (BlockInfiniteNumericBounds, ValueError, "non-negative"),
        (BlockWrongNumericBoundsType, TypeError, "return DeviceNumericBounds"),
    ),
)
def test_custom_device_numeric_bounds_are_exactly_validated(
    block_class: type[BlockVectorControl],
    error_type: type[Exception],
    message: str,
) -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "invalid_bounds",
                    "coefficients": [1.0],
                }
            ],
        }
    ]
    invalid_spec = replace(_VECTOR_CONTROL_SPEC, block_class=block_class)
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(*DEFAULT_ENV_LOGIC.device_specs, invalid_spec),
    )

    with pytest.raises(error_type, match=message):
        _hems(configs, env_logic=logic)


@pytest.mark.parametrize(
    ("block_class", "error_type", "message"),
    (
        (BlockMissingConstraintBounds, ValueError, "DeviceSpec order"),
        (BlockMisnamedConstraintBounds, ValueError, "DeviceSpec order"),
        (BlockFloat64ConstraintBounds, TypeError, "float32 scalar"),
        (BlockNegativeConstraintBounds, ValueError, "non-negative"),
    ),
)
def test_custom_constraint_numeric_bounds_are_exactly_validated(
    block_class: type[BlockVectorControl],
    error_type: type[Exception],
    message: str,
) -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "invalid_constraint_bounds",
                    "coefficients": [1.0],
                }
            ],
        }
    ]
    constraint = ConstraintSpec(
        name="vector_limit",
        raw_name="vector_limit_units",
        raw_margin_field="raw_soc_margin",
        normalised_margin_field="normalised_soc_margin",
    )
    invalid_spec = replace(
        _VECTOR_CONTROL_SPEC,
        block_class=block_class,
        constraints=(constraint,),
    )
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(*DEFAULT_ENV_LOGIC.device_specs, invalid_spec),
    )

    with pytest.raises(error_type, match=message):
        _hems(configs, env_logic=logic)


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
    assert not np.isclose(
        *np.asarray(plans[0].batched_blocks.power_to_temperature)
    )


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
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(
            *DEFAULT_ENV_LOGIC.device_specs,
            _VECTOR_CONTROL_SPEC,
        ),
    )
    env = _hems(configs, action_type=action_type, env_logic=logic)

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

    state = _reset(env, soc=0.0)
    policy_action = jnp.ones((5,), dtype=action_dtype)
    action_components = env._agent_actions_to_control_components(
        {"home": policy_action}
    )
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
        next_state.soc,
        np.asarray([6.0, 14.0, 5.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(compiled_state.soc, next_state.soc)


def test_controllable_batch_result_requires_exact_float32_vector() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "invalid",
                    "coefficients": [1.0],
                }
            ],
        }
    ]
    invalid_spec = replace(
        _VECTOR_CONTROL_SPEC,
        block_class=BlockIntegerControl,
    )
    env = _hems(
        configs,
        env_logic=replace(
            DEFAULT_ENV_LOGIC,
            device_specs=(*DEFAULT_ENV_LOGIC.device_specs, invalid_spec),
        ),
    )
    state = _reset(env, soc=0.0)

    with pytest.raises(ValueError, match="actual_power must be float32"):
        _jitted_step(env, state, jnp.zeros((1,), dtype=jnp.float32))


def test_controllable_observation_requires_exact_float32_vector() -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "invalid",
                    "coefficients": [1.0],
                }
            ],
        }
    ]
    invalid_spec = replace(
        _VECTOR_CONTROL_SPEC,
        block_class=BlockIntegerObserveControl,
    )
    env = _hems(
        configs,
        env_logic=replace(
            DEFAULT_ENV_LOGIC,
            device_specs=(*DEFAULT_ENV_LOGIC.device_specs, invalid_spec),
        ),
    )

    with pytest.raises(ValueError, match="observe resource must be float32"):
        _reset(env, soc=0.0)


@pytest.mark.parametrize(
    ("block_class", "message"),
    (
        (BlockBadMetadataControl, "metadata_values.*finite"),
        (BlockIntegerBoundsControl, "initial_state_bounds initial.*float32"),
    ),
)
def test_custom_block_static_metadata_is_validated_at_build_time(
    block_class: type,
    message: str,
) -> None:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "vector_control",
                    "device_name": "invalid",
                    "coefficients": [1.0],
                }
            ],
        }
    ]
    invalid_spec = replace(_VECTOR_CONTROL_SPEC, block_class=block_class)

    with pytest.raises(ValueError, match=message):
        _hems(
            configs,
            env_logic=replace(
                DEFAULT_ENV_LOGIC,
                device_specs=(*DEFAULT_ENV_LOGIC.device_specs, invalid_spec),
            ),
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
        capacity_scale: float,
        default_action_type: str,
    ) -> "BlockPlainControl":
        del dt, episode_length, capacity_scale, default_action_type
        return cls(gain=float(config.get("gain", 1.0)))

    def metadata_values(self) -> tuple[float, float, float, float]:
        return 1.0, 1.0, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(abs(self.gain)),
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    def get_action_space(self) -> Box:
        return Box(-1, 1, (1,))


_PLAIN_CONTROL_SPEC = DeviceSpec(
    type_name="plain_control",
    block_class=BlockPlainControl,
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

    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(
            *DEFAULT_ENV_LOGIC.device_specs,
            _PLAIN_CONTROL_SPEC,
        ),
    )
    with pytest.raises(TypeError) as error:
        _hems(configs, env_logic=logic)
    message = str(error.value)
    assert "plain_control" in message
    assert "registered JAX PyTree" in message


@struct.dataclass
class ReactiveProbeMeasurements(CopperPlateMeasurements):
    """Exact reactive-power vector observed at the network boundary."""

    q_kVAr: jax.Array  # float32 (A,)


@struct.dataclass
class ReactiveProbeNetwork:
    """Minimal typed network that exposes the received reactive power."""

    meter_to_bus: jax.Array  # int32 (A,)
    substation_import_limit_kW: float = struct.field(pytree_node=False, default=100.0)
    substation_export_limit_kW: float = struct.field(
        pytree_node=False, default=100.0
    )
    episode_length: int = struct.field(pytree_node=False, default=24)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def injection_component_abs_limit(self) -> np.float32:
        return np.float32(np.finfo(np.float32).max)

    @staticmethod
    def initial_state() -> StatelessNetworkState:
        return StatelessNetworkState()

    @staticmethod
    def numeric_bounds(
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        bound = np.float32(
            max(aggregate_p_abs_kW, aggregate_q_abs_kVAr)
        )
        return NetworkNumericBounds(
            substation_p_abs_kW=bound,
            substation_q_abs_kVAr=bound,
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )

    def step(
        self,
        state: StatelessNetworkState,
        p_kW: jax.Array,
        q_kVAr: jax.Array,
        profile_values=None,
    ) -> NetworkStep:
        del profile_values
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, int(self.meter_to_bus.shape[0])
        )
        reactive_power_kVAr = jnp.sum(q_kVAr, dtype=jnp.float32)
        return NetworkStep(
            state=state,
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
    for spec in DEFAULT_ENV_LOGIC.device_specs
)


def test_custom_q_over_p_reaches_typed_network_boundary():
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery("battery")],
        }
    ]
    network = ReactiveProbeNetwork(
        meter_to_bus=jnp.asarray([0], dtype=jnp.int32)
    )
    env = HEMS(
        agent_configs=configs,
        hours=24,
        dt=1.0,
        environment_parameters=_params(capacity_scale=1.0),
        episode_provider=_provider_for(configs),
        env_logic=replace(
            DEFAULT_ENV_LOGIC,
            device_specs=_HIGH_Q_SPECS,
        ),
        network=network,
    )
    np.testing.assert_allclose(
        env.device_q_over_p,
        np.asarray([0.75], dtype=np.float32),
    )

    state = _reset(env, soc=5.0)
    next_state, _ = _jitted_step(
        env,
        state,
        jnp.ones((1,), dtype=jnp.float32),
    )
    # The battery consumes 5 kW, so Q/P=0.75 sends float32 (A,) = [3.75].
    assert float(next_state.substation_power) == pytest.approx(3.75)
