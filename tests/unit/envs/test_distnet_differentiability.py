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
    network = DistributionNetwork.create(
        network_name=network_name,
        num_meters=1,
        seed=42,
        v_min=0.90,
        v_max=1.10,
        i_limit=300.0,
        episode_length=1,
        feeder_base_load_scale=0.2,
        meter_to_bus=[None],
        distribution_derivative="implicit",
    )
    network_state = network.initial_state()

    def network_outputs(
        network: DistributionNetwork,
        active_power_kW: jax.Array,
    ):
        active_power = jnp.reshape(active_power_kW, (1,)).astype(jnp.float32)
        reactive_power = jnp.float32(0.2) * active_power
        network_step = network.step(
            network_state,
            active_power,
            reactive_power,
        )
        return (
            network_step.substation_p_kW,
            network_step.measurements.bus_voltage_pu,
            network_step.status.converged,
        )

    def objective(network: DistributionNetwork, active_power_kW: jax.Array):
        slack_power_kW, bus_voltage_pu, converged = network_outputs(
            network,
            active_power_kW,
        )
        objective_value = slack_power_kW + jnp.float32(100.0) * jnp.mean(
            bus_voltage_pu
        )
        return objective_value, converged

    operating_point = jnp.float32(25.0)
    difference_step = jnp.float32(0.25)
    implicit_network = network
    unrolled_network = network.replace(distribution_derivative="unrolled")
    implicit_value, implicit_converged = objective(
        implicit_network,
        operating_point,
    )
    implicit_slack_power, implicit_voltage, _ = network_outputs(
        implicit_network,
        operating_point,
    )
    unrolled_value, unrolled_converged = objective(
        unrolled_network,
        operating_point,
    )
    unrolled_slack_power, unrolled_voltage, _ = network_outputs(
        unrolled_network,
        operating_point,
    )
    implicit_gradient = jax.jit(
        jax.vmap(
            jax.grad(lambda power: objective(implicit_network, power)[0])
        )
    )(operating_point[None])[0]
    unrolled_gradient = jax.grad(
        lambda power: objective(unrolled_network, power)[0]
    )(operating_point)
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
    np.testing.assert_allclose(
        implicit_slack_power,
        unrolled_slack_power,
        rtol=2e-5,
    )
    np.testing.assert_allclose(
        implicit_voltage,
        unrolled_voltage,
        rtol=2e-5,
        atol=1e-7,
    )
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


def test_implicit_y_matches_explicit_zbus_without_retaining_dense_inverse():
    """Protect the alternative Y-only representation and its root VJP."""
    common_arguments = {
        "network_name": "ieee13",
        "num_meters": 1,
        "seed": 42,
        "v_min": 0.90,
        "v_max": 1.10,
        "i_limit": 300.0,
        "episode_length": 1,
        "feeder_base_load_scale": 0.2,
        "meter_to_bus": [None],
        "distribution_derivative": "implicit",
    }
    explicit_network = DistributionNetwork.create(**common_arguments)
    implicit_y_network = DistributionNetwork.create(
        **common_arguments,
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver="native_gmres",
    )
    state = explicit_network.initial_state()

    def objective(network, active_power_kW):
        active_power = jnp.reshape(active_power_kW, (1,)).astype(jnp.float32)
        network_step = network.step(
            state,
            active_power,
            jnp.float32(0.2) * active_power,
        )
        value = network_step.substation_p_kW + jnp.float32(100.0) * jnp.mean(
            network_step.measurements.bus_voltage_pu
        )
        return value, network_step.status.converged

    operating_point = jnp.float32(25.0)
    explicit_value, explicit_converged = objective(
        explicit_network,
        operating_point,
    )
    implicit_y_value, implicit_y_converged = objective(
        implicit_y_network,
        operating_point,
    )
    explicit_gradient = jax.grad(
        lambda power: objective(explicit_network, power)[0]
    )(operating_point)
    implicit_y_gradient = jax.grad(
        lambda power: objective(implicit_y_network, power)[0]
    )(operating_point)

    assert bool(explicit_converged)
    assert bool(implicit_y_converged)
    assert implicit_y_network.feeder.pf_model.Z_jax is None
    assert not hasattr(implicit_y_network.feeder.pf_model, "Z")
    np.testing.assert_allclose(implicit_y_value, explicit_value, rtol=2.0e-5)
    np.testing.assert_allclose(
        implicit_y_gradient,
        explicit_gradient,
        rtol=2.0e-4,
        atol=2.0e-5,
    )


def test_distnet_gradient_composes_device_and_voltage_outputs() -> None:
    """Protect the certified public action-to-TimeStep derivative path."""
    # Keep the original seed-42 operating point independent of placement-pool fixes.
    agent_configs = [
        {
            "agent_name": "battery_agent",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "net_index": 34,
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
                    "net_index": 18,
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
                    "net_index": 14,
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

    def make_environment(
        distribution_derivative: str,
        action_type: str = "continuous",
    ) -> DistNetEnv:
        return DistNetEnv(
            agent_configs=agent_configs,
            hours=2,
            dt=1.0,
            episode_provider=provider,
            network_name="ieee13",
            environment_parameters=EnvironmentParameters(
                v_min=1.01,
                v_max=1.011,
                distribution_derivative=distribution_derivative,
                capacity_scale=1.0,
            ),
            action_type=action_type,
        )

    implicit_environment = make_environment("implicit")
    unrolled_environment = make_environment("unrolled")
    discrete_environment = make_environment(
        "implicit",
        action_type="discrete",
    )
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
    discrete_state, _ = discrete_environment.reset(
        jax.random.PRNGKey(0),
        initial_profiles,
    )
    agent_names = tuple(implicit_environment.agents)
    constraint_names = tuple(implicit_environment.agent_constraint_names)

    def episode_objective(environment, initial_state, requested_power_kW):
        state = initial_state
        objective = jnp.float32(0.0)
        all_network_steps_converged = jnp.asarray(True)
        violation_totals = jnp.zeros(
            (len(constraint_names) + 1,),
            dtype=jnp.float32,
        )
        for time_index in range(2):
            state, time_step = environment.step_from_requested_power(
                jax.random.PRNGKey(time_index + 1),
                state,
                requested_power_kW[time_index],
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

    requested_power_kW = jnp.asarray(
        [[3.5, 3.2, 4.5], [-4.0, 0.6, 0.25]],
        dtype=jnp.float32,
    )
    implicit_value, implicit_converged, violation_totals = episode_objective(
        implicit_environment,
        implicit_state,
        requested_power_kW,
    )
    unrolled_value, unrolled_converged, _ = episode_objective(
        unrolled_environment,
        unrolled_state,
        requested_power_kW,
    )
    discrete_value, discrete_converged, _ = episode_objective(
        discrete_environment,
        discrete_state,
        requested_power_kW,
    )
    implicit_gradient = jax.jit(
        jax.grad(
            lambda action: episode_objective(
                implicit_environment,
                implicit_state,
                action,
            )[0]
        )
    )(requested_power_kW)
    unrolled_gradient = jax.grad(
        lambda action: episode_objective(
            unrolled_environment,
            unrolled_state,
            action,
        )[0]
    )(requested_power_kW)
    discrete_gradient = jax.grad(
        lambda power: episode_objective(
            discrete_environment,
            discrete_state,
            power,
        )[0]
    )(requested_power_kW)

    direction = jnp.asarray(
        [[0.3, -0.4, 0.5], [-0.2, 0.1, -0.6]],
        dtype=jnp.float32,
    )
    direction = direction / jnp.linalg.norm(direction)
    difference_step = jnp.float32(0.01)
    upper_value = episode_objective(
        implicit_environment,
        implicit_state,
        requested_power_kW + difference_step * direction,
    )[0]
    lower_value = episode_objective(
        implicit_environment,
        implicit_state,
        requested_power_kW - difference_step * direction,
    )[0]
    directional_finite_difference = (upper_value - lower_value) / (
        jnp.float32(2.0) * difference_step
    )

    assert bool(implicit_converged)
    assert bool(unrolled_converged)
    assert bool(discrete_converged)
    assert np.all(np.asarray(violation_totals) > 0.0)
    np.testing.assert_allclose(implicit_value, unrolled_value, rtol=2e-5)
    np.testing.assert_allclose(implicit_value, discrete_value, rtol=2e-5)
    np.testing.assert_allclose(
        implicit_gradient,
        unrolled_gradient,
        rtol=2e-4,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        implicit_gradient,
        discrete_gradient,
        rtol=2e-4,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        jnp.vdot(implicit_gradient, direction),
        directional_finite_difference,
        rtol=2e-3,
        atol=2e-4,
    )
