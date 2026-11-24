"""Numerical evidence for the built-in implicit distribution adjoint."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters
from sageflex.networks.distribution import DistributionNetwork
from envs.test_distnet_env import _episode_step, _provider_for


@pytest.mark.parametrize("representation", ("explicit_zbus", "implicit_zbus", "transmission"))
def test_native_adjoint_hyperparameters_change_gradient_not_forward(representation):
    """Protect public factory wiring and leave the physical solve unchanged."""
    from sageflex.networks import TransmissionNetwork

    settings = dict(native_adjoint_tolerance=1e-6, native_adjoint_regularization=.1)
    defaults = dict(native_adjoint_tolerance=1e-2, native_adjoint_regularization=1e-5)
    if representation == "transmission":
        make_network = lambda **options: TransmissionNetwork.create(
            transmission_linear_solver="native_gmres", **options,
        )
        baseline = make_network()
        powers = baseline.specified_power()
        solve = lambda network, scale: network.solve_pf(powers[0]*scale, powers[1]*scale)
    else:
        make_network = lambda **options: DistributionNetwork.create(
            network_name="ieee13", num_meters=1, seed=42,
            distribution_power_flow=representation,
            distribution_linear_solver="native_gmres", **options,
        )
        baseline = make_network()
        solve = lambda network, scale: network.solve_pf(jnp.asarray([scale]), jnp.asarray([.2*scale]))

    explicit_defaults, changed = make_network(**defaults), make_network(**settings)
    def objective(network, scale):
        return solve(network, scale).substation_p_kW / 1000.

    value_and_grad = jax.jit(jax.value_and_grad(objective, argnums=1))
    scale = jnp.float64(1.)
    reference_value, reference_gradient = value_and_grad(baseline, scale)
    default_value, default_gradient = value_and_grad(explicit_defaults, scale)
    changed_value, changed_gradient = value_and_grad(changed, scale)
    assert all(bool(solve(network, scale).status.converged) for network in (baseline, changed))
    np.testing.assert_allclose(default_value, reference_value, rtol=1e-6)
    # Independent native solves are approximate; scalar-system tests check
    # the exact default formula without requiring cross-compile reproducibility.
    assert all(np.isfinite(gradient) for gradient in (
        reference_gradient, default_gradient, changed_gradient,
    ))
    np.testing.assert_allclose(changed_value, reference_value, rtol=1e-6)
    assert np.isfinite(changed_gradient) and not np.isclose(changed_gradient, reference_gradient, rtol=1e-3, atol=1e-9)


@pytest.mark.parametrize("network_name", ("ieee13", "4Bus-DY-Bal", "ieee8500"))
def test_complete_direct_adjoint_matches_independent_pq_and_eager(network_name):
    """Protect reactive-power signs, delta coupling and compact power units."""
    backend = "sparsax_klu" if jax.default_backend() == "cpu" else "spineax_cudss"
    network = DistributionNetwork.create(
        network_name=network_name, num_meters=1, seed=42,
        feeder_base_load_scale=.2, distribution_power_flow="implicit_zbus",
        distribution_linear_solver=backend,
    )

    def objective(powers):
        solved = network.solve_pf(powers[:1], powers[1:])
        voltage = solved.measurements.bus_voltage_pu[network.feeder.energised_phase_indices]
        return solved.substation_p_kW / 1000. + .1 * voltage.mean()

    powers = jnp.asarray([3., .8], dtype=jnp.float32)
    gradient = jax.jit(jax.grad(objective))(powers)
    # The public measurements are float32; avoid a sub-ULP Q perturbation.
    perturbations = .25 * jnp.eye(2, dtype=jnp.float32)
    differences = jax.vmap(lambda delta: (objective(powers + delta) - objective(powers - delta)) / .5)(perturbations)
    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(gradient, differences, rtol=5e-3, atol=2e-6)
    with jax.disable_jit():
        eager_gradient = jax.grad(objective)(powers)
    np.testing.assert_allclose(eager_gradient, gradient, rtol=2e-5, atol=1e-7)


def test_complete_direct_adjoint_nested_batches_scan_and_failed_row():
    """Keep fresh complete factors correct across batches and a long VJP."""
    backend = "sparsax_klu" if jax.default_backend() == "cpu" else "spineax_cudss"
    network = DistributionNetwork.create(
        network_name="ieee13", num_meters=1, seed=42,
        feeder_base_load_scale=.2, distribution_power_flow="implicit_zbus",
        distribution_linear_solver=backend,
    )

    def objective(powers):
        solved = network.solve_pf(powers[:1], powers[1:])
        return solved.substation_p_kW / 1000.

    powers = jnp.asarray([3., .8], dtype=jnp.float32)
    scales = jnp.asarray([[.9, 1.], [1.1, 1.2]], dtype=jnp.float32)
    batches = scales[:, :, None] * powers
    independent = jax.jit(jax.vmap(jax.vmap(jax.grad(objective))))(batches)
    summed = jax.jit(jax.grad(lambda batch: jax.vmap(jax.vmap(objective))(batch).sum()))(batches)
    np.testing.assert_allclose(summed, independent, rtol=2e-5, atol=1e-7)
    factors = jnp.linspace(.95, 1.05, 12, dtype=jnp.float32)

    def scanned_cost(batch):
        def advance(total, multiplier):
            cost = jax.vmap(jax.vmap(objective))(batch * multiplier).sum()
            return total + cost, None
        return jax.lax.scan(advance, jnp.float32(0.), factors)[0]

    differentiate = jax.jit(jax.grad(scanned_cost))
    gradient = differentiate(batches)
    expected = jax.vmap(lambda multiplier: multiplier * jax.vmap(jax.vmap(jax.grad(objective)))(
        batches * multiplier))(factors).sum(axis=0)
    np.testing.assert_allclose(gradient, expected, rtol=2e-5, atol=1e-7)
    np.testing.assert_allclose(differentiate(batches), gradient, rtol=2e-5, atol=1e-7)
    mixed = jnp.stack((powers, jnp.asarray([1e5, .8], dtype=jnp.float32)))
    solved = jax.jit(jax.vmap(lambda pq: network.solve_pf(pq[:1], pq[1:])))(mixed)
    gradients = jax.jit(jax.vmap(jax.grad(objective)))(mixed)
    np.testing.assert_array_equal(solved.status.converged, [True, False])
    np.testing.assert_allclose(gradients[0], jax.grad(objective)(powers), rtol=2e-5, atol=1e-7)
    assert np.any(~np.isfinite(gradients[1]))


@pytest.mark.parametrize("network_name", ("ieee13", "eulv_reduced", "ieee123"))
def test_approximate_distribution_gradient_preserves_forward_and_direction(
    network_name: str,
) -> None:
    """Keep native approximate coverage and the precise unrolled FD reference."""
    common_arguments = dict(
        network_name=network_name,
        num_meters=1,
        seed=42,
        v_min=0.90,
        v_max=1.10,
        i_limit=300.0,
        feeder_base_load_scale=0.2,
        meter_to_bus=[None],
    )
    network = DistributionNetwork.create(
        **common_arguments,
        distribution_power_flow="explicit_zbus",
        distribution_linear_solver="native_bicgstab",
        distribution_derivative="implicit",
    )

    def network_outputs(
        network: DistributionNetwork,
        active_power_kW: jax.Array,
    ):
        active_power = jnp.reshape(active_power_kW, (1,)).astype(jnp.float32)
        reactive_power = jnp.float32(0.2) * active_power
        power_flow_output = network.solve_pf(
            active_power,
            reactive_power,
        )
        return (
            power_flow_output.substation_p_kW,
            power_flow_output.measurements.bus_voltage_pu,
            power_flow_output.status.converged,
        )

    def objective(network: DistributionNetwork, active_power_kW: jax.Array):
        slack_power_kW, bus_voltage_pu, converged = network_outputs(
            network,
            active_power_kW,
        )
        objective_value = slack_power_kW + jnp.float32(100.0) * jnp.mean(bus_voltage_pu)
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
        jax.vmap(jax.grad(lambda power: objective(implicit_network, power)[0]))
    )(operating_point[None])[0]
    unrolled_gradient = jax.grad(lambda power: objective(unrolled_network, power)[0])(
        operating_point
    )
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
    # The native policy is approximate; it no longer promises tight FD error.
    assert bool(jnp.isfinite(implicit_gradient))
    assert float(jnp.vdot(implicit_gradient, unrolled_gradient)) > 0.0
    np.testing.assert_allclose(
        unrolled_gradient,
        finite_difference,
        rtol=1e-3,
        atol=2e-5,
    )


@pytest.mark.parametrize("linear_solver", ("native_gmres", "native_bicgstab"))
def test_implicit_y_forward_and_backend_gradient_policy(linear_solver):
    """Keep Y-only forward equivalence and finite, aligned native sensitivities."""
    common_arguments = {
        "network_name": "ieee13",
        "num_meters": 1,
        "seed": 42,
        "v_min": 0.90,
        "v_max": 1.10,
        "i_limit": 300.0,
        "feeder_base_load_scale": 0.2,
        "meter_to_bus": [None],
        "distribution_derivative": "implicit",
    }
    explicit_network = DistributionNetwork.create(
        **{**common_arguments, "distribution_derivative": "unrolled"},
        distribution_power_flow="explicit_zbus",
        distribution_linear_solver=linear_solver,
    )
    implicit_y_network = DistributionNetwork.create(
        **common_arguments,
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver=linear_solver,
    )

    def objective(network, active_power_kW):
        active_power = jnp.reshape(active_power_kW, (1,)).astype(jnp.float32)
        power_flow_output = network.solve_pf(
            active_power,
            jnp.float32(0.2) * active_power,
        )
        value = power_flow_output.substation_p_kW + jnp.float32(100.0) * jnp.mean(
            power_flow_output.measurements.bus_voltage_pu
        )
        return value, power_flow_output.status.converged

    operating_point = jnp.float32(25.0)
    explicit_value, explicit_converged = objective(
        explicit_network,
        operating_point,
    )
    implicit_y_value, implicit_y_converged = objective(
        implicit_y_network,
        operating_point,
    )
    explicit_gradient = jax.grad(lambda power: objective(explicit_network, power)[0])(
        operating_point
    )
    implicit_y_gradient = jax.grad(
        lambda power: objective(implicit_y_network, power)[0]
    )(operating_point)

    assert bool(explicit_converged)
    assert bool(implicit_y_converged)
    assert implicit_y_network.feeder.pf_model.Z_jax is None
    assert not hasattr(implicit_y_network.feeder.pf_model, "Z")
    np.testing.assert_allclose(implicit_y_value, explicit_value, rtol=2.0e-5)
    assert bool(jnp.isfinite(implicit_y_gradient))
    assert float(jnp.vdot(implicit_y_gradient, explicit_gradient)) > 0.0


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
                distribution_power_flow=(
                    "explicit_zbus" if distribution_derivative == "unrolled" else "implicit_zbus"
                ),
                distribution_linear_solver=(
                    "native_bicgstab" if distribution_derivative == "unrolled" else "native_lu"
                ),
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
                    jnp.sum(time_step.constraints.normalised_agent_violations[name])
                    for name in constraint_names
                ],
                dtype=jnp.float32,
            )
            voltage_violation = time_step.constraints.normalised_global_violations[
                "voltage"
            ]
            step_violations = jnp.concatenate(
                (agent_violations, voltage_violation[None])
            )
            objective = (
                objective
                - jnp.float32(1000.0) * sum(time_step.rewards.values())
                + jnp.sum(step_violations)
            )
            violation_totals = violation_totals + step_violations
            all_network_steps_converged = (
                all_network_steps_converged
                & (time_step.constraints.global_applicability["voltage"])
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
