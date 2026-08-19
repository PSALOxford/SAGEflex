"""Numerical evidence for the built-in implicit distribution adjoint."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters
from sageflex.envs.networks.distribution import DistributionNetwork
from envs.test_distnet_env import _episode_step, _provider_for


@pytest.mark.parametrize("network_name", ("ieee13", "eulv_reduced", "ieee123"))
def test_implicit_distribution_gradient_matches_unrolled_and_finite_difference(
    network_name: str,
) -> None:
    """Protect the three certified feeder topologies and the JIT VJP path."""
    implicit_network = DistributionNetwork.create(
        network_name=network_name,
        num_meters=1,
        seed=42,
        v_min=0.90,
        v_max=1.10,
        i_limit=300.0,
        episode_length=1,
        feeder_base_load_scale=0.2,
        meter_to_bus=[None],
        distribution_pf_mode="implicit_bicgstab",
    )
    unrolled_network = implicit_network.replace(distribution_pf_mode="unrolled")
    network_state = implicit_network.initial_state()

    def objective(network: DistributionNetwork, active_power_kW: jax.Array):
        active_power = jnp.reshape(active_power_kW, (1,)).astype(jnp.float32)
        reactive_power = jnp.float32(0.2) * active_power
        network_step = network.step(
            network_state,
            active_power,
            reactive_power,
        )
        objective_value = network_step.substation_p_kW + jnp.float32(100.0) * (
            jnp.mean(network_step.measurements.bus_voltage_pu)
        )
        return objective_value, network_step.status.converged

    operating_point = jnp.float32(25.0)
    implicit_value, implicit_converged = objective(
        implicit_network,
        operating_point,
    )
    unrolled_value, unrolled_converged = objective(
        unrolled_network,
        operating_point,
    )
    implicit_gradient = jax.jit(
        jax.grad(lambda power: objective(implicit_network, power)[0])
    )(operating_point)
    unrolled_gradient = jax.grad(
        lambda power: objective(unrolled_network, power)[0]
    )(operating_point)

    difference_step = jnp.float32(0.25)
    upper_value, _ = objective(
        implicit_network,
        operating_point + difference_step,
    )
    lower_value, _ = objective(
        implicit_network,
        operating_point - difference_step,
    )
    finite_difference = (upper_value - lower_value) / (
        jnp.float32(2.0) * difference_step
    )

    assert bool(implicit_converged)
    assert bool(unrolled_converged)
    np.testing.assert_allclose(implicit_value, unrolled_value, rtol=2e-5)
    np.testing.assert_allclose(
        implicit_gradient,
        unrolled_gradient,
        rtol=2e-4,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        implicit_gradient,
        finite_difference,
        rtol=1e-3,
        atol=2e-5,
    )


def test_distnet_gradient_composes_device_and_voltage_outputs() -> None:
    """Protect the certified public action-to-TimeStep derivative path."""
    agent_configs = [
        {
            "agent_name": "battery_agent",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 10.0,
                    "max_power": 5.0,
                    "end_soc_target": 9.0,
                    "use_nonlinear_efficiency": False,
                    "device_safe_clipping": True,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 2.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 1.0,
                },
            ],
        },
        {
            "agent_name": "heat_pump_agent",
            "devices": [
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 4.0,
                    "p_rated_ref": 5.6,
                    "c_th": 2.0,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 22.0,
                    "deadband": 1.0,
                    "device_safe_clipping": True,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 2.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 1.0,
                },
            ],
        },
        {
            "agent_name": "generator_agent",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "generator_main",
                    "p_min": 0.0,
                    "p_max": 5.0,
                    "ramp_up": 0.1,
                    "ramp_down": 0.1,
                    "device_safe_clipping": True,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 2.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 1.0,
                },
            ],
        },
    ]
    provider = _provider_for(
        agent_configs,
        episode_length=2,
        num_parallel_envs=1,
    )

    def make_environment(power_flow_mode: str) -> DistNetEnv:
        return DistNetEnv(
            agent_configs=agent_configs,
            hours=2,
            dt=1.0,
            episode_provider=provider,
            network_name="ieee13",
            environment_parameters=EnvironmentParameters(
                v_min=1.01,
                v_max=1.011,
                distribution_pf_mode=power_flow_mode,
                capacity_scale=1.0,
            ),
        )

    implicit_environment = make_environment("implicit_bicgstab")
    unrolled_environment = make_environment("unrolled")
    initial_profiles = _episode_step(provider, 0)
    transition_profiles = _episode_step(provider, 1)
    implicit_state, _ = implicit_environment.reset(
        jax.random.PRNGKey(0),
        initial_profiles,
    )
    unrolled_state, _ = unrolled_environment.reset(
        jax.random.PRNGKey(0),
        initial_profiles,
    )
    agent_names = tuple(implicit_environment.agents)
    constraint_names = tuple(implicit_environment.agent_constraint_names)

    def episode_objective(environment, initial_state, actions):
        state = initial_state
        objective = jnp.float32(0.0)
        all_network_steps_converged = jnp.asarray(True)
        violation_totals = jnp.zeros(
            (len(constraint_names) + 1,),
            dtype=jnp.float32,
        )
        for time_index in range(2):
            actions_by_agent = {
                agent_name: actions[time_index, agent_index : agent_index + 1]
                for agent_index, agent_name in enumerate(agent_names)
            }
            state, time_step = environment.step(
                jax.random.PRNGKey(time_index + 1),
                state,
                actions_by_agent,
                transition_profiles,
            )
            agent_violations = jnp.asarray(
                [
                    jnp.sum(
                        time_step.constraints.normalised_agent_violations[name]
                    )
                    for name in constraint_names
                ],
                dtype=jnp.float32,
            )
            voltage_violation = (
                time_step.constraints.normalised_global_violations["voltage"]
            )
            step_violations = jnp.concatenate(
                (agent_violations, voltage_violation[None])
            )
            objective = objective - jnp.float32(1000.0) * sum(
                time_step.rewards.values()
            ) + jnp.sum(step_violations)
            violation_totals = violation_totals + step_violations
            all_network_steps_converged = all_network_steps_converged & (
                time_step.constraints.global_applicability["voltage"]
            )
        return objective, all_network_steps_converged, violation_totals

    actions = jnp.asarray(
        [[0.7, 0.6, 0.8], [-0.8, -0.7, -0.9]],
        dtype=jnp.float32,
    )
    implicit_value, implicit_converged, violation_totals = episode_objective(
        implicit_environment,
        implicit_state,
        actions,
    )
    unrolled_value, unrolled_converged, _ = episode_objective(
        unrolled_environment,
        unrolled_state,
        actions,
    )
    implicit_gradient = jax.jit(
        jax.grad(
            lambda action: episode_objective(
                implicit_environment,
                implicit_state,
                action,
            )[0]
        )
    )(actions)
    unrolled_gradient = jax.grad(
        lambda action: episode_objective(
            unrolled_environment,
            unrolled_state,
            action,
        )[0]
    )(actions)

    direction = jnp.asarray(
        [[0.3, -0.4, 0.5], [-0.2, 0.1, -0.6]],
        dtype=jnp.float32,
    )
    direction = direction / jnp.linalg.norm(direction)
    difference_step = jnp.float32(0.01)
    upper_value = episode_objective(
        implicit_environment,
        implicit_state,
        actions + difference_step * direction,
    )[0]
    lower_value = episode_objective(
        implicit_environment,
        implicit_state,
        actions - difference_step * direction,
    )[0]
    directional_finite_difference = (upper_value - lower_value) / (
        jnp.float32(2.0) * difference_step
    )

    assert bool(implicit_converged)
    assert bool(unrolled_converged)
    assert np.all(np.asarray(violation_totals) > 0.0)
    np.testing.assert_allclose(implicit_value, unrolled_value, rtol=2e-5)
    np.testing.assert_allclose(
        implicit_gradient,
        unrolled_gradient,
        rtol=2e-4,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        jnp.vdot(implicit_gradient, direction),
        directional_finite_difference,
        rtol=2e-3,
        atol=2e-4,
    )
