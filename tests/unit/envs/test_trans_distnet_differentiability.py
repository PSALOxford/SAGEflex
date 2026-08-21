"""Numerical evidence for the coupled implicit power-flow derivative path."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks.transmission_nr_sparse import (
    TransmissionNRSparse,
    make_pv_connection_case,
)
from envs.test_trans_distnet_env import _env


def test_transmission_implicit_gradient_matches_unrolled_and_finite_difference():
    """Protect the case14 root VJP and failed-forward rejection."""
    case = make_pv_connection_case("case14", 10)
    solver = TransmissionNRSparse(
        case.ybus,
        case.p_inj,
        case.q_inj,
        case.slack_idx,
        case.pv_idx,
        case.pq_idx,
        case.v_mag_init,
        case.theta_init,
    )
    base_active_power = jnp.asarray(case.p_inj, dtype=solver.real_dtype)
    base_reactive_power = jnp.asarray(case.q_inj, dtype=solver.real_dtype)
    connection_index = 9

    def objective(load_scale, derivative, num_iterations=10):
        active_power = base_active_power.at[connection_index].add(
            -jnp.asarray(0.01, dtype=solver.real_dtype) * load_scale
        )
        voltage, angle, _ = solver.solve_batch(
            active_power[jnp.newaxis, :],
            base_reactive_power[jnp.newaxis, :],
            num_iterations=num_iterations,
            use_vmap=True,
            derivative=derivative,
        )
        return jnp.sum(voltage) + jnp.asarray(0.1) * jnp.sum(angle)

    operating_point = jnp.asarray(1.0, dtype=solver.real_dtype)
    implicit_gradient = jax.jit(
        jax.grad(lambda scale: objective(scale, "implicit"))
    )(operating_point)
    unrolled_gradient = jax.grad(
        lambda scale: objective(scale, "unrolled")
    )(operating_point)
    difference_step = jnp.asarray(1.0e-4, dtype=solver.real_dtype)
    finite_difference = (
        objective(operating_point + difference_step, "unrolled")
        - objective(operating_point - difference_step, "unrolled")
    ) / (2.0 * difference_step)

    np.testing.assert_allclose(
        implicit_gradient,
        unrolled_gradient,
        rtol=1.0e-8,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        implicit_gradient,
        finite_difference,
        rtol=1.0e-6,
        atol=1.0e-9,
    )
    three_iteration_gradient = jax.grad(
        lambda scale: objective(scale, "implicit", num_iterations=3)
    )(operating_point)
    assert bool(jnp.isfinite(three_iteration_gradient))
    failed_forward_gradient = jax.grad(
        lambda scale: objective(scale, "implicit", num_iterations=1)
    )(operating_point)
    assert bool(jnp.isnan(failed_forward_gradient))


def test_trans_distnet_gradient_composes_both_network_levels():
    """Protect reward and continuous constraints through the coupled step."""
    environment = _env(
        distribution_v_min=1.01,
        distribution_v_max=1.011,
        transmission_v_min=1.05,
        transmission_v_max=1.051,
        transmission_line_mva_limit=1.0,
    )
    discrete_environment = _env(
        action_type="discrete",
        distribution_v_min=1.01,
        distribution_v_max=1.011,
        transmission_v_min=1.05,
        transmission_v_max=1.051,
        transmission_line_mva_limit=1.0,
    )
    episode_step = environment.episode_provider.episode_step()
    initial_state, _ = environment.reset(jax.random.PRNGKey(0), episode_step)

    def coupled_outputs(requested_power_kW):
        _, time_step = environment.step_from_requested_power(
            jax.random.PRNGKey(1),
            initial_state,
            requested_power_kW,
            episode_step,
        )
        global_violations = time_step.constraints.normalised_global_violations
        agent_violation = sum(
            jnp.sum(violation)
            for violation in (
                time_step.constraints.normalised_agent_violations.values()
            )
        )
        return jnp.stack(
            (
                time_step.rewards["home_0"],
                global_violations["distribution_voltage"],
                global_violations["transmission_voltage"],
                global_violations["transmission_lineflow"],
                agent_violation,
            )
        )

    def coupled_objective(requested_power_kW):
        return jnp.sum(coupled_outputs(requested_power_kW))

    requested_power_kW = jnp.asarray([1.25], dtype=jnp.float32)
    implicit_gradient = jax.jit(jax.grad(coupled_objective))(
        requested_power_kW
    )
    # Transmission outputs cross the public float32 boundary. A 0.1 kW step
    # stays in the same active branches while remaining resolvable.
    difference_step = jnp.asarray([1.0e-1], dtype=jnp.float32)
    finite_difference = (
        coupled_objective(requested_power_kW + difference_step)
        - coupled_objective(requested_power_kW - difference_step)
    ) / (2.0 * difference_step[0])
    batched_gradients = jax.jit(jax.vmap(jax.grad(coupled_objective)))(
        jnp.asarray([[-1.25], [1.25]], dtype=jnp.float32)
    )

    discrete_state, _ = discrete_environment.reset(
        jax.random.PRNGKey(0),
        episode_step,
    )

    def discrete_objective(power_kW):
        _, time_step = discrete_environment.step_from_requested_power(
            jax.random.PRNGKey(1),
            discrete_state,
            power_kW,
            episode_step,
        )
        return jnp.sum(
            jnp.stack(
                tuple(time_step.rewards.values())
                + tuple(
                    time_step.constraints.normalised_global_violations.values()
                )
                + tuple(
                    jnp.sum(violation)
                    for violation in (
                        time_step.constraints.normalised_agent_violations.values()
                    )
                )
            )
        )

    discrete_gradient = jax.grad(discrete_objective)(requested_power_kW)

    assert implicit_gradient.shape == (1,)
    assert batched_gradients.shape == (2, 1)
    assert bool(jnp.all(jnp.isfinite(batched_gradients)))
    assert bool(jnp.all(jnp.isfinite(discrete_gradient)))
    assert float(jnp.linalg.norm(implicit_gradient)) > 0.0
    np.testing.assert_allclose(
        implicit_gradient[0],
        finite_difference,
        rtol=5.0e-3,
        atol=5.0e-4,
    )
    np.testing.assert_allclose(
        implicit_gradient,
        discrete_gradient,
        rtol=5.0e-3,
        atol=5.0e-4,
    )
