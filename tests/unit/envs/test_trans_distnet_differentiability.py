"""Numerical evidence for the coupled implicit power-flow derivative path."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.networks.transmission_nr_sparse import (
    TransmissionNRSparse,
    make_pv_connection_case,
)
from envs.test_trans_distnet_env import _env


@pytest.mark.parametrize("linear_solver", ("native_gmres", "native_bicgstab", "sparsax_klu"))
def test_transmission_implicit_gradient_policy_and_forward_convergence(linear_solver):
    """Keep adaptive convergence and accurate direct or approximate native VJPs."""
    if linear_solver == "sparsax_klu" and jax.default_backend() != "cpu":
        pytest.skip("sparsax_klu is CPU-only.")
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
        linear_solver=linear_solver,
    )
    base_active_power = jnp.asarray(case.p_inj, dtype=solver.real_dtype)
    base_reactive_power = jnp.asarray(case.q_inj, dtype=solver.real_dtype)
    connection_index = 9

    def objective(load_scale, max_iterations=10):
        active_power = base_active_power.at[connection_index].add(
            -jnp.asarray(0.01, dtype=solver.real_dtype) * load_scale
        )
        voltage, angle, _, _ = solver.solve_batch(
            active_power[jnp.newaxis, :],
            base_reactive_power[jnp.newaxis, :],
            max_iterations=max_iterations,
            use_vmap=True,
        )
        return jnp.sum(voltage) + jnp.asarray(0.1) * jnp.sum(angle)

    operating_point = jnp.asarray(1.0, dtype=solver.real_dtype)
    active_power = base_active_power.at[connection_index].add(
        -jnp.asarray(0.01, dtype=solver.real_dtype) * operating_point
    )
    _, _, residual, iterations = solver.solve_batch(
        active_power[jnp.newaxis, :],
        base_reactive_power[jnp.newaxis, :],
        max_iterations=10,
        use_vmap=True,
    )
    assert float(residual[0]) <= 1.0e-5
    assert 0 < int(iterations[0]) < 10

    implicit_gradient = jax.jit(jax.grad(objective))(operating_point)
    difference_step = jnp.asarray(1.0e-4, dtype=solver.real_dtype)
    finite_difference = (
        objective(operating_point + difference_step)
        - objective(operating_point - difference_step)
    ) / (2.0 * difference_step)

    if linear_solver == "sparsax_klu":
        np.testing.assert_allclose(
            implicit_gradient,
            finite_difference,
            rtol=1.0e-6,
            atol=1.0e-9,
        )
    else:
        assert bool(jnp.isfinite(implicit_gradient))
        assert float(implicit_gradient * finite_difference) > 0.0
    three_iteration_gradient = jax.grad(
        lambda scale: objective(scale, max_iterations=3)
    )(operating_point)
    assert bool(jnp.isfinite(three_iteration_gradient))
    failed_forward_gradient = jax.grad(
        lambda scale: objective(scale, max_iterations=1)
    )(operating_point)
    assert bool(jnp.isnan(failed_forward_gradient))


def test_spineax_mixed_iteration_batch_reuses_factor_state():
    """Protect single-use cuDSS factors when batch rows stop separately."""
    case = make_pv_connection_case("case14", 10)
    try:
        solver = TransmissionNRSparse(
            case.ybus,
            case.p_inj,
            case.q_inj,
            case.slack_idx,
            case.pv_idx,
            case.pq_idx,
            case.v_mag_init,
            case.theta_init,
            linear_solver="spineax_cudss",
        )
    except (ImportError, RuntimeError) as error:
        pytest.skip(str(error))

    load_scales = jnp.asarray([100.0, 150.0], dtype=solver.real_dtype)
    active_power = jnp.broadcast_to(
        jnp.asarray(case.p_inj, dtype=solver.real_dtype),
        (load_scales.shape[0], len(case.p_inj)),
    ).at[:, 9].add(-0.01 * load_scales)
    reactive_power = jnp.broadcast_to(
        jnp.asarray(case.q_inj, dtype=solver.real_dtype),
        active_power.shape,
    )
    solver_state = jax.tree.map(
        lambda leaf: jnp.broadcast_to(
            leaf,
            (load_scales.shape[0],) + leaf.shape,
        ),
        solver.initial_state(),
    )

    @jax.jit
    def solve_batch(state):
        return jax.vmap(
            lambda p_inj, q_inj, row_state: solver.solve_with_state(
                p_inj,
                q_inj,
                row_state,
                max_iterations=20,
                convergence_tolerance=1.0e-5,
            )
        )(active_power, reactive_power, state)

    first_solve = solve_batch(solver_state)
    jax.block_until_ready(first_solve)
    rebuilds_before_reuse = solver.cudss.rebuild_count()
    second_solve = solve_batch(first_solve[4])
    jax.block_until_ready(second_solve)
    rebuilds_after_reuse = solver.cudss.rebuild_count()

    def voltage_objective(scale, row_state):
        p_injection = jnp.asarray(case.p_inj, dtype=solver.real_dtype).at[9].add(
            -0.01 * scale
        )
        voltage, _, _, _, _ = solver.solve_with_state(
            p_injection,
            jnp.asarray(case.q_inj, dtype=solver.real_dtype),
            row_state,
            max_iterations=20,
            convergence_tolerance=1.0e-5,
        )
        return jnp.sum(voltage)

    gradients = jax.jit(
        jax.vmap(jax.grad(voltage_objective), in_axes=(0, 0))
    )(load_scales, first_solve[4])

    np.testing.assert_array_equal(first_solve[3], np.asarray([3, 4]))
    assert bool(jnp.all(first_solve[2] <= 1.0e-5))
    assert bool(jnp.all(jnp.isfinite(gradients)))
    assert rebuilds_after_reuse == rebuilds_before_reuse


def test_spineax_nested_batches_reuse_state_across_forward_and_gradient_calls():
    """Keep factors usable across lazy preparation and both grad/vmap orders."""
    if jax.default_backend() != "gpu":
        pytest.skip("Requires a CUDA 13 GPU and the cuda13-spineax extra.")
    pytest.importorskip("spineax")
    from sageflex.networks import TransmissionNetwork

    network = TransmissionNetwork.create(
        case_name="case14", transmission_linear_solver="spineax_cudss"
    )
    scales = jnp.asarray([[0.8, 0.9], [1.0, 1.1]], dtype=jnp.float64)
    state = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, scales.shape + leaf.shape),
        network.initial_solver_state(),
    )

    def evaluate_one(scale, row_state):
        p_inj, q_inj = network.specified_power(
            jnp.full(network.fixed_demand_indices.shape, scale)
        )
        power_flow = network.solve_pf(p_inj, q_inj, solver_state=row_state)
        objective = (
            power_flow.substation_p_kW / 100_000.0
            + 0.1 * jnp.mean(power_flow.measurements.bus_voltage_pu)
        )
        return objective, power_flow

    evaluate_batch = jax.vmap(jax.vmap(evaluate_one))
    forward = jax.jit(evaluate_batch)
    differentiate = jax.jit(
        jax.vmap(jax.vmap(jax.value_and_grad(evaluate_one, has_aux=True)))
    )

    def batch_objective(load_scales, batch_state):
        objectives, power_flow = evaluate_batch(load_scales, batch_state)
        return jnp.sum(objectives), power_flow

    differentiate_sum = jax.jit(jax.value_and_grad(batch_objective, has_aux=True))

    values, first = jax.block_until_ready(forward(scales, state))
    ((gradient_values, differentiated), gradients) = jax.block_until_ready(
        differentiate(scales, first.solver_state)
    )
    rebuilds = network.solver.cudss.rebuild_count()
    ((_, repeated), repeated_gradients) = jax.block_until_ready(
        differentiate(scales, differentiated.solver_state)
    )
    assert network.solver.cudss.rebuild_count() == rebuilds
    ((_, summed), summed_gradients) = jax.block_until_ready(
        differentiate_sum(scales, repeated.solver_state)
    )
    final_values, final = jax.block_until_ready(forward(scales, summed.solver_state))

    for solved in (first, differentiated, repeated, summed, final):
        assert bool(jnp.all(solved.status.converged))
        np.testing.assert_allclose(
            solved.measurements.bus_voltage_pu,
            first.measurements.bus_voltage_pu,
            rtol=1e-7,
        )
        np.testing.assert_array_equal(solved.status.iterations, first.status.iterations)
    np.testing.assert_allclose(gradient_values, values, rtol=1e-7)
    np.testing.assert_allclose(final_values, values, rtol=1e-7)
    assert bool(jnp.all(jnp.isfinite(gradients)))
    np.testing.assert_allclose(repeated_gradients, gradients, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(summed_gradients, gradients, rtol=1e-10, atol=1e-12)

    step = jnp.float64(1e-3)
    plus, plus_flow = jax.block_until_ready(forward(scales + step, final.solver_state))
    minus, minus_flow = jax.block_until_ready(forward(scales - step, plus_flow.solver_state))
    assert bool(jnp.all(plus_flow.status.converged & minus_flow.status.converged))
    np.testing.assert_allclose(gradients, (plus - minus) / (2 * step), rtol=5e-3)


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
