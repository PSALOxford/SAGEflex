"""Certification tests for the continuous HEMS copper-plate derivative path."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs.tools.differentiability import (
    DISTNET_V0_DIFFERENTIABILITY,
    HEMS_CERTIFIED_INITIAL_STATE,
    HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY,
    TRANSDISTNET_V0_DIFFERENTIABILITY,
)
from sageflex.envs.hems import HEMS
from sageflex.envs.tools.logic import DEFAULT_ENV_LOGIC

from .test_device_batch_plans import _battery, _hems, _reset
from .test_env_base import _episode_step, _params, _provider_for


def _two_battery_env():
    return _hems(
        [
            {
                "agent_name": "home",
                "devices": [
                    _battery("battery_active", capacity=10.0),
                    _battery("battery_slack", capacity=10.0),
                ],
            }
        ],
        hours=4,
    )


def _full_fleet_configs():
    generator = {
        "type": "gen",
        "device_name": "generator",
        "p_min": 0.0,
        "p_max": 5.0,
        "ramp_up": 0.1,
        "ramp_down": 0.1,
    }
    return [
        {
            "agent_name": "home",
            "devices": [
                    {
                        "type": "demand",
                        "device_name": "demand",
                        "peak_power_kW": 3.0,
                    },
                    {
                        "type": "solar",
                        "device_name": "solar",
                        "peak_power_kW": 1.0,
                    },
                    _battery("battery", capacity=20.0),
                    {
                        "type": "heat_pump",
                        "device_name": "heat_pump",
                        "theta_r": 20.0,
                        "p_rated": 4.0,
                    },
                generator,
            ],
        }
    ]


def _full_fleet_env():
    return _hems(
        _full_fleet_configs(),
        hours=4,
        split_episode_count=1,
    )


def test_pending_environments_advertise_no_derivative_capabilities():
    for signature in (
        DISTNET_V0_DIFFERENTIABILITY,
        TRANSDISTNET_V0_DIFFERENTIABILITY,
    ):
        assert signature.status == "pending"
        assert signature.derivative_inputs == ()
        assert signature.derivative_outputs == ()
        assert signature.derivative_directions == ()
        assert signature.derivative_parameters == ()
        assert signature.reset_domain == ()


def test_agent_margin_is_worst_case_without_changing_violation_sum():
    env = _two_battery_env()
    state = _reset(env).replace(
        soc=jnp.asarray([9.5, 5.0], dtype=jnp.float32)
    )
    actions = {"home": jnp.asarray([1.0, 0.0], dtype=jnp.float32)}

    device_step = env._step_devices(state, actions)
    metrics = env._aggregate_agent_metrics(state, device_step.buffers)
    constraint_index = env.constraint_index["soc_step"]
    # Device tensors are float32 (D, K); owner tensors are float32 (A, K).
    device_margins = device_step.buffers.raw_constraint_margins[:, constraint_index]
    device_violations = device_step.buffers.raw_constraints[:, constraint_index]
    np.testing.assert_allclose(device_violations, jax.nn.relu(device_margins))
    np.testing.assert_allclose(
        metrics.raw_constraints[0, constraint_index],
        jnp.sum(jax.nn.relu(device_margins)),
    )
    np.testing.assert_allclose(
        metrics.raw_constraint_margins[0, constraint_index],
        jnp.max(device_margins),
    )

    _, time_step = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        _episode_step(env.episode_provider, 1),
    )
    np.testing.assert_array_equal(
        time_step.constraints.agent_applicability["soc_step"],
        [True],
    )
    np.testing.assert_array_equal(
        time_step.constraints.agent_applicability["temp_step"],
        [False],
    )
    np.testing.assert_array_equal(
        time_step.constraints.raw_agent_margins["temp_step_degC"],
        np.zeros((1,), dtype=np.float32),
    )


def test_substation_margin_active_inactive_and_boundary():
    env = _two_battery_env()

    def capacity_values(load):
        network_step = env.network.step(
            env.network.initial_state(),
            jnp.asarray([load], dtype=jnp.float32),  # float32 (A,)
            jnp.zeros((1,), dtype=jnp.float32),
        )
        output = env.interpret_network_step(network_step)
        return (
            output.raw_constraint_margins["substation_kW"],
            output.raw_constraints["substation_kW"],
        )

    for load, expected_margin, expected_violation in (
        (12.0, 2.0, 2.0),
        (5.0, -5.0, 0.0),
        (10.0, 0.0, 0.0),
    ):
        margin_value, violation_value = capacity_values(load)
        np.testing.assert_allclose(
            margin_value,
            expected_margin,
        )
        np.testing.assert_allclose(
            violation_value,
            expected_violation,
        )

    margin = lambda load: capacity_values(load)[0]
    violation = lambda load: capacity_values(load)[1]
    # The inactive signed margin still carries useful local sensitivity.
    np.testing.assert_allclose(jax.grad(margin)(5.0), 1.0)
    # At the import boundary JAX differentiates max through its unique import
    # branch, while relu uses the zero subgradient at exactly zero.
    np.testing.assert_allclose(jax.grad(margin)(10.0), 1.0)
    np.testing.assert_allclose(jax.grad(violation)(10.0), 0.0)


def test_unclipped_margin_keeps_gradient_when_physical_state_is_clipped():
    env = _two_battery_env()
    state = _reset(env).replace(
        soc=jnp.asarray([9.5, 5.0], dtype=jnp.float32)
    )
    constraint_index = env.constraint_index["soc_step"]

    def clipped_state_and_margin(action):
        device_step = env._step_devices(
            state,
            {"home": jnp.asarray([action, 0.0], dtype=jnp.float32)},
        )
        return (
            device_step.state_updates["soc"][0],
            device_step.buffers.raw_constraint_margins[0, constraint_index],
        )

    state_gradient = jax.grad(lambda x: clipped_state_and_margin(x)[0])(1.0)
    margin_gradient = jax.grad(lambda x: clipped_state_and_margin(x)[1])(1.0)
    np.testing.assert_allclose(state_gradient, 0.0)
    assert float(jnp.abs(margin_gradient)) > 0.0


def _rollout_outputs(env, initial_state, actions):
    """Return float32 (T, 13): reward and every raw/normalised margin."""
    next_step = _episode_step(env.episode_provider, 1)

    def step(state, action):
        next_state, time_step = env.step(
            jax.random.PRNGKey(2),
            state,
            {"home": action},
            next_step,
        )
        raw_margins = time_step.constraints.raw_agent_margins
        normalised_margins = time_step.constraints.normalised_agent_margins
        values = jnp.stack(
            [
                time_step.rewards["home"],
                raw_margins["soc_step_kWh"][0],
                raw_margins["soc_end_kWh"][0],
                raw_margins["temp_step_degC"][0],
                raw_margins["temp_end_degC"][0],
                raw_margins["gen_ramp_kW"][0],
                time_step.constraints.raw_global_margins["substation_kW"],
                normalised_margins["soc_step"][0],
                normalised_margins["soc_end"][0],
                normalised_margins["temp_step"][0],
                normalised_margins["temp_end"][0],
                normalised_margins["gen_ramp"][0],
                time_step.constraints.normalised_global_margins["substation"],
            ]
        ).astype(jnp.float32)
        return next_state, values

    _, outputs = jax.lax.scan(step, initial_state, actions)
    return outputs


def test_action_jacobian_matches_jit_and_finite_difference():
    env = _full_fleet_env()
    assert (
        env.differentiability_signature
        == HEMS_COPPER_PLATE_ACTION_DIFFERENTIABILITY
    )
    initial_state, _ = env.reset_from_state(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
        tuple(
            jnp.asarray(values, dtype=jnp.float32)
            for values in HEMS_CERTIFIED_INITIAL_STATE
        ),
    )
    # Columns follow the configured controllable order: battery, HP, generator.
    actions = jnp.tile(
        jnp.asarray([[0.1, -0.6, 0.0]], dtype=jnp.float32),
        (4, 1),
    )  # float32 (T, C)
    rollout = lambda x: _rollout_outputs(env, initial_state, x)

    eager_outputs = rollout(actions)
    compiled_outputs = jax.jit(rollout)(actions)
    eager_jacobian = jax.jacrev(rollout)(actions)  # float32 (T, 13, T, C)
    compiled_jacobian = jax.jit(jax.jacrev(rollout))(actions)
    assert eager_outputs.shape == (4, 13)
    assert eager_outputs.dtype == jnp.float32
    assert eager_jacobian.shape == (4, 13, 4, 3)
    assert eager_jacobian.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(eager_jacobian)))
    # Each certified output has an active fixture with a nonzero action path.
    output_gradient_norms = jnp.sqrt(
        jnp.sum(jnp.square(eager_jacobian), axis=(0, 2, 3))
    )  # float32 (13,)
    assert bool(jnp.all(output_gradient_norms > 0.0))
    np.testing.assert_allclose(compiled_outputs, eager_outputs, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(compiled_jacobian, eager_jacobian, rtol=1e-5, atol=1e-6)

    epsilon = jnp.asarray(1e-3, dtype=jnp.float32)
    flat_actions = actions.reshape(-1)
    basis = jnp.eye(flat_actions.size, dtype=jnp.float32) * epsilon

    def central_difference(direction):
        positive = rollout((flat_actions + direction).reshape(actions.shape))
        negative = rollout((flat_actions - direction).reshape(actions.shape))
        return (positive - negative) / (2.0 * epsilon)

    finite_difference = jax.vmap(central_difference)(basis)
    finite_difference = jnp.moveaxis(finite_difference, 0, -1)
    analytic = eager_jacobian.reshape((4, 13, -1))
    np.testing.assert_allclose(
        analytic,
        finite_difference,
        rtol=3e-2,
        atol=3e-3,
    )


def test_nonfinite_network_inputs_do_not_produce_plausible_finite_outputs():
    env = _full_fleet_env()
    def margin(load):
        network_step = env.network.step(
            env.network.initial_state(),
            jnp.asarray([load], dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
        return env.interpret_network_step(network_step).raw_constraint_margins[
            "substation_kW"
        ]

    for invalid_value in (jnp.nan, jnp.inf):
        assert not bool(jnp.isfinite(margin(invalid_value)))


def test_policy_parameter_gradient_is_a_separate_integration_check():
    env = _hems(
        [{"agent_name": "home", "devices": [_battery("battery", capacity=20.0)]}],
        hours=4,
    )
    initial_state = _reset(env).replace(
        soc=jnp.asarray([5.0], dtype=jnp.float32)
    )

    def policy_objective(parameters):
        # This policy composition is outside the environment certificate itself.
        actions = jnp.tanh(parameters)[:, None]  # float32 (T, C)
        return _rollout_outputs(env, initial_state, actions)[:, 0].sum()

    parameters = jnp.full((4,), 0.2, dtype=jnp.float32)
    gradient = jax.grad(policy_objective)(parameters)
    assert gradient.shape == (4,)
    assert gradient.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(jnp.linalg.norm(gradient)) > 0.0


def test_custom_environment_logic_does_not_inherit_the_certificate():
    custom_logic = replace(DEFAULT_ENV_LOGIC)
    env = _hems(
        [{"agent_name": "home", "devices": [_battery("battery")]}],
        hours=4,
        env_logic=custom_logic,
    )
    assert env.differentiability_signature.status == "pending"
    assert "DEFAULT_ENV_LOGIC" in env.differentiability_signature.reason


def test_other_fleet_and_static_parameters_do_not_inherit_certificate():
    two_battery_env = _two_battery_env()
    assert two_battery_env.differentiability_signature.status == "pending"

    changed_configs = _full_fleet_configs()
    changed_configs[0]["devices"][2]["capacity"] = 21.0
    changed_env = _hems(changed_configs, hours=4)
    assert changed_env.differentiability_signature.status == "pending"
    assert "certified fixture" in changed_env.differentiability_signature.reason

    scaled_env = _hems(
        _full_fleet_configs(),
        hours=4,
        capacity_scale=0.5,
        split_episode_count=1,
    )
    assert scaled_env.differentiability_signature.status == "pending"
    assert "certified fixture" in scaled_env.differentiability_signature.reason


def test_unsafe_finite_profile_does_not_inherit_certificate():
    configs = _full_fleet_configs()
    provider = _provider_for(
        configs,
        episode_length=4,
        split_episode_count=1,
    )
    provider._batch["agent"]["import_price"] = jnp.full(
        (1, 1, 4),
        3.0e38,
        dtype=jnp.float32,
    )
    env = HEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        environment_parameters=_params(capacity_scale=1.0),
        episode_provider=provider,
    )

    assert env.differentiability_signature.status == "pending"
    assert "certified fixture" in env.differentiability_signature.reason


def test_later_unsafe_episode_does_not_inherit_fixture_certificate():
    configs = _full_fleet_configs()
    provider = _provider_for(
        configs,
        episode_length=4,
        split_episode_count=2,
    )
    original_get_episode_profiles = provider.get_episode_profiles

    def get_episode_profiles(split_index: int, split: str = "train"):
        episode = original_get_episode_profiles(split_index, split)
        if split_index == 1:
            episode["agent"]["import_price"] = np.full(
                (1, 4),
                3.0e38,
                dtype=np.float32,
            )
        return episode

    provider.get_episode_profiles = get_episode_profiles
    env = HEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        environment_parameters=_params(capacity_scale=1.0),
        episode_provider=provider,
    )

    assert env.differentiability_signature.status == "pending"
    assert "certified fixture" in env.differentiability_signature.reason


def test_zero_normalisation_denominator_is_pending():
    env = _hems(
        [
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
        ],
        hours=4,
    )
    assert env.differentiability_signature.status == "pending"
    assert "end_soc_target must be > 0" in env.differentiability_signature.reason
