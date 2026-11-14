"""Numerical tests for the HEMS physical-action derivative path."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs import HEMS

from .test_device_batch_plans import _battery, _hems, _reset
from .test_env_base import _episode_step, _params, _provider_for


HEMS_NUMERICAL_INITIAL_STATE = (
    (0.0, 0.0, 5.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 20.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0),
)


class ActionEffortHEMS(HEMS):
    def rewards(
        self,
        previous_state,
        actions,
        device_output,
        agent_metrics,
        power_flow_output,
        next_state,
        costs,
        constraints,
    ):
        rewards = super().rewards(
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
            costs,
            constraints,
        )
        effort = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        effort = effort.at[self.action_component_to_agent].add(actions ** 2)
        return rewards - 0.03 * effort


def test_gradient_steps_preserve_policy_action_rewards_and_derivatives():
    agents = [{"agent_name": "home", "devices": [_battery("battery")]}]
    env = ActionEffortHEMS(
        agent_configs=agents,
        hours=4,
        dt=1.0,
        action_type="continuous",
        environment_parameters=_params(),
        episode_provider=_provider_for(agents, episode_length=4),
    )
    state = _reset(env, stored_energy_kWh=5.0)
    key = jax.random.PRNGKey(1)
    next_profiles = _episode_step(env.episode_provider, 1)

    def rewards_for_each_entry(action):
        commands = {"home": jnp.asarray([action])}
        _, ordinary = env.step(key, state, commands, next_profiles)
        _, gradient_step, converged = env.step_with_solver_status(
            key,
            state,
            commands,
            next_profiles,
        )
        _, physical_step = env.step_from_requested_power(
            key,
            state,
            env.decode_actions_to_requested_power(commands),
            next_profiles,
            policy_actions=commands,
        )
        return jnp.stack(
            (
                ordinary.rewards["home"],
                gradient_step.rewards["home"],
                physical_step.rewards["home"],
            )
        ), converged

    # The second command clips physically, but its policy-effort penalty does
    # not: the original command cannot be reconstructed from clipped kW.
    commands = jnp.asarray([0.2, 1.7], dtype=jnp.float32)
    batch_rewards = jax.vmap(rewards_for_each_entry)
    with jax.disable_jit():
        eager, converged = batch_rewards(commands)
    compiled, _ = jax.jit(batch_rewards)(commands)
    assert bool(jnp.all(converged))
    np.testing.assert_allclose(compiled, eager, atol=1e-6)
    np.testing.assert_allclose(eager, jnp.repeat(eager[:, :1], 3, axis=1))
    jacobian = jax.jit(
        jax.vmap(jax.jacrev(lambda action: rewards_for_each_entry(action)[0]))
    )(commands)
    np.testing.assert_allclose(jacobian, jnp.repeat(jacobian[:, :1], 3, axis=1))
    np.testing.assert_allclose(jacobian[1], -0.06 * commands[1], atol=1e-6)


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


def _full_fleet_env(action_type: str = "continuous"):
    return _hems(
        _full_fleet_configs(),
        hours=4,
        split_episode_count=1,
        action_type=action_type,
    )


def test_agent_margin_is_worst_case_without_changing_violation_sum():
    env = _two_battery_env()
    state = _reset(env).replace(
        stored_energy_kWh=jnp.asarray([9.5, 5.0], dtype=jnp.float32)
    )
    actions = {"home": jnp.asarray([1.0, 0.0], dtype=jnp.float32)}

    device_output = env.device_step(state, jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    metrics = env.aggregate_agent_metrics(state, device_output.buffers)
    constraint_index = env.constraint_index["soc_step"]
    # Device tensors are float32 (D, K); owner tensors are float32 (A, K).
    device_margins = device_output.buffers.raw_constraint_margins[:, constraint_index]
    device_violations = device_output.buffers.raw_constraints[:, constraint_index]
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
    state = _reset(env)
    actions = {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }
    device_output = env.device_step(state, jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    metrics = env.aggregate_agent_metrics(state, device_output.buffers)

    def capacity_values(load):
        power_flow_output = env.network.solve_pf(
            jnp.asarray([load], dtype=jnp.float32),  # float32 (A,)
            jnp.zeros((1,), dtype=jnp.float32),
        )
        output = env.constraints(
            state, actions, device_output, metrics, power_flow_output, state
        )
        return (
            output.raw_global_margins["substation_kW"],
            output.raw_global_violations["substation_kW"],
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
        stored_energy_kWh=jnp.asarray([9.5, 5.0], dtype=jnp.float32)
    )
    constraint_index = env.constraint_index["soc_step"]

    def clipped_state_and_margin(action):
        device_output = env.device_step(
            state,
            jnp.asarray([action, 0.0], dtype=jnp.float32),
        )
        return (
            device_output.state_updates["stored_energy_kWh"][0],
            device_output.buffers.raw_constraint_margins[0, constraint_index],
        )

    state_gradient = jax.grad(lambda x: clipped_state_and_margin(x)[0])(1.0)
    margin_gradient = jax.grad(lambda x: clipped_state_and_margin(x)[1])(1.0)
    np.testing.assert_allclose(state_gradient, 0.0)
    assert float(jnp.abs(margin_gradient)) > 0.0


def _rollout_outputs(env, initial_state, requested_power_kW):
    """Return float32 (T, 13): reward and every raw/normalised margin."""
    next_step = _episode_step(env.episode_provider, 1)

    def step(state, requested_step_power_kW):
        next_state, time_step = env.step_from_requested_power(
            jax.random.PRNGKey(2),
            state,
            requested_step_power_kW,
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

    _, outputs = jax.lax.scan(step, initial_state, requested_power_kW)
    return outputs


def test_action_jacobian_matches_jit_and_finite_difference():
    env = _full_fleet_env()
    discrete_env = _full_fleet_env(action_type="discrete")
    initial_state, _ = env.reset_from_state(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
        tuple(
            jnp.asarray(values, dtype=jnp.float32)
            for values in HEMS_NUMERICAL_INITIAL_STATE
        ),
    )
    # Columns follow the configured controllable order: battery, HP, generator.
    requested_power_kW = jnp.tile(
        jnp.asarray([[0.5, 0.8, 2.5]], dtype=jnp.float32),
        (4, 1),
    )  # float32 (T, K), decoded requested power
    np.testing.assert_allclose(
        env.decode_actions_to_requested_power(
            {"home": jnp.asarray([0.1, -0.6, 0.0], dtype=jnp.float32)}
        ),
        requested_power_kW[0],
    )
    rollout = lambda power: _rollout_outputs(env, initial_state, power)

    eager_outputs = rollout(requested_power_kW)
    compiled_outputs = jax.jit(rollout)(requested_power_kW)
    eager_jacobian = jax.jacrev(rollout)(requested_power_kW)  # float32 (T, 13, T, K)
    compiled_jacobian = jax.jit(jax.jacrev(rollout))(requested_power_kW)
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
    flat_power = requested_power_kW.reshape(-1)
    basis = jnp.eye(flat_power.size, dtype=jnp.float32) * epsilon

    def central_difference(direction):
        positive = rollout((flat_power + direction).reshape(requested_power_kW.shape))
        negative = rollout((flat_power - direction).reshape(requested_power_kW.shape))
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

    discrete_initial_state, _ = discrete_env.reset_from_state(
        jax.random.PRNGKey(0),
        _episode_step(discrete_env.episode_provider, 0),
        tuple(
            jnp.asarray(values, dtype=jnp.float32)
            for values in HEMS_NUMERICAL_INITIAL_STATE
        ),
    )
    np.testing.assert_allclose(
        _rollout_outputs(
            discrete_env,
            discrete_initial_state,
            requested_power_kW,
        ),
        eager_outputs,
        rtol=1e-6,
        atol=1e-6,
    )


def test_nonfinite_network_inputs_do_not_produce_plausible_finite_outputs():
    env = _full_fleet_env()
    state = _reset(env)
    actions = {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }
    device_output = env.device_step(state, jnp.concatenate(tuple(actions[agent] for agent in env.agents)))
    metrics = env.aggregate_agent_metrics(state, device_output.buffers)

    def margin(load):
        power_flow_output = env.network.solve_pf(
            jnp.asarray([load], dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
        return env.constraints(
            state, actions, device_output, metrics, power_flow_output, state
        ).raw_global_margins["substation_kW"]

    for invalid_value in (jnp.nan, jnp.inf):
        assert not bool(jnp.isfinite(margin(invalid_value)))


def test_policy_parameter_gradient_is_a_separate_integration_check():
    env = _hems(
        [{"agent_name": "home", "devices": [_battery("battery", capacity=20.0)]}],
        hours=4,
    )
    initial_state = _reset(env).replace(
        stored_energy_kWh=jnp.asarray([5.0], dtype=jnp.float32)
    )

    def policy_objective(parameters):
        # This policy composition is outside the environment certificate itself.
        actions = jnp.tanh(parameters)[:, None]  # float32 (T, C)
        requested_power_kW = jax.vmap(
            lambda action: env.decode_actions_to_requested_power({"home": action})
        )(actions)
        return _rollout_outputs(
            env,
            initial_state,
            requested_power_kW,
        )[:, 0].sum()

    parameters = jnp.full((4,), 0.2, dtype=jnp.float32)
    gradient = jax.grad(policy_objective)(parameters)
    assert gradient.shape == (4,)
    assert gradient.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(jnp.linalg.norm(gradient)) > 0.0
