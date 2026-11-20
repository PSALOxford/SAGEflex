"""Independent transmission starts, pivoted sparse solves and converged-root gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from sageflex.networks import TransmissionNetwork
from sageflex.networks.linear_solvers import load_spineax_cudss
from sageflex.networks.native_lu import SparseLU
from sageflex.networks.transmission_nr_sparse import TransmissionNRSparse


def test_independent_starts_preserve_setpoints_and_convergence_counts():
    network = TransmissionNetwork.create(transmission_linear_solver="native_lu")
    solver = network.solver
    p, q = network.specified_power()
    vm, va, *_ = solver.solve_with_state(p, q, convergence_tolerance=1e-10)
    voltage = jnp.stack((vm, vm + 0.025))
    angle = jnp.stack((va, va - 0.04))

    def batch(v, a, steps):
        return jax.vmap(lambda vi, ai: network.solve_pf(
            p, q, initial_voltage_pu=vi, initial_angle_rad=ai, max_iterations=steps,
            convergence_tolerance=1e-8,
        ))(v, a)

    initial = batch(voltage, angle, 0)
    expected_v = np.broadcast_to(solver.V_mag_base, voltage.shape).copy()
    expected_v[:, solver.q_idx] = voltage[:, solver.q_idx]
    expected_a = np.broadcast_to(solver.Theta_base, angle.shape).copy()
    expected_a[:, solver.p_idx] = angle[:, solver.p_idx]
    np.testing.assert_allclose(initial.measurements.bus_voltage_pu, expected_v, rtol=1e-7)
    np.testing.assert_allclose(initial.measurements.bus_angle_rad, expected_a, rtol=1e-7)
    flow = jax.jit(lambda v, a: batch(v, a, 20))(voltage, angle)
    assert int(flow.status.iterations[0]) == 0 and int(flow.status.iterations[1]) > 0
    assert np.all(flow.status.converged)
    np.testing.assert_allclose(flow.measurements.bus_voltage_pu[1], vm, rtol=1e-7)
    np.testing.assert_allclose(flow.measurements.bus_angle_rad[1], va, rtol=1e-7)


@pytest.mark.parametrize("use_vmap", [False, True])
def test_solve_batch_matches_single_solves_with_shared_and_per_grid_guesses(use_vmap):
    network = TransmissionNetwork.create(transmission_linear_solver="native_lu")
    solver = network.solver
    p, q = network.specified_power()
    vm, va, *_ = solver.solve_with_state(p, q, convergence_tolerance=1e-10)
    powers = jnp.stack((p, p * 1.01)), jnp.stack((q, q * 1.01))
    magnitudes = [vm.tolist(), (vm + .015).tolist()]
    angle = va.tolist()
    actual = solver.solve_batch(*powers, initial_voltage_pu=magnitudes, initial_angle_rad=angle,
                                convergence_tolerance=1e-8, use_vmap=use_vmap)
    separate = [solver.solve_with_state(pi, qi, initial_voltage_pu=v, initial_angle_rad=angle,
                                        convergence_tolerance=1e-8)[:4]
                for pi, qi, v in zip(*powers, magnitudes, strict=True)]
    for batched, singles in zip(actual, zip(*separate, strict=True), strict=True):
        np.testing.assert_allclose(batched, np.stack(singles), atol=1e-12)
    assert int(actual[3][0]) == 0 and int(actual[3][1]) > 0


def test_sparse_fronts_select_pivot_rows_for_each_system():
    # The ring has multiple fronts. Opposite cyclic shifts need different
    # pivot rows even though their sparse storage and zero diagonal coincide.
    n = 139
    row = np.arange(n)
    pattern = sp.coo_matrix((np.ones(3*n), (
        np.tile(row, 3), np.r_[row, (row + 1) % n, (row - 1) % n],
    )), shape=(n, n)).tocsr()
    rows, columns = pattern.nonzero()
    plan = SparseLU.from_pattern(rows, columns, row)
    rhs = jnp.cos(jnp.arange(n) * 0.1)
    coefficients = jnp.stack([jnp.asarray((columns == (rows + shift) % n), jnp.float64)
                              for shift in (1, -1)])
    solutions = jax.jit(jax.vmap(lambda a: plan.solve(a, rhs)))(coefficients)
    for a, x in zip(coefficients, solutions, strict=True):
        matrix = sp.csr_matrix((np.asarray(a), (rows, columns)), shape=(n, n))
        np.testing.assert_allclose(matrix @ x, rhs, rtol=1e-12, atol=1e-12)


def test_finite_bus_step_with_one_inaccurate_equation_uses_wider_pivots():
    # These rows have one, two, or three coefficients. A large independent
    # equation makes a global residual norm insensitive to the small subsystem.
    coupled = np.array([[4., 1., 0.], [1., 3., -.5], [0., -.5, 2.]])
    regular = sp.block_diag((coupled, sp.eye(127)), format="csr")
    regular.eliminate_zeros()
    regular[-1, -1] = 1e16
    fragile = regular.copy()
    fragile[0, 0] = 1e-18
    rows, columns = regular.nonzero()
    n = regular.shape[0]
    plan = SparseLU.from_pattern(rows, columns, np.arange(n))
    expected = np.linspace(.75, 1.5, n)
    expected[:3] = [1.25, .875, -.375]
    coefficients = np.stack((regular.data, fragile.data))
    rhs = np.stack((regular @ expected, fragile @ expected))

    estimates = jax.jit(jax.vmap(plan.bus_schur.solve))(coefficients, rhs)
    candidate = np.asarray(estimates[1])
    assert np.all(np.isfinite(candidate))
    residual = np.abs(fragile @ candidate - rhs[1])
    scale = abs(fragile) @ np.abs(candidate) + np.abs(rhs[1])
    np.testing.assert_array_equal(np.flatnonzero(residual > 1e-11 * scale), [1])
    np.testing.assert_allclose(estimates[0], expected, rtol=1e-12, atol=1e-12)
    solutions = jax.jit(jax.vmap(plan.solve))(coefficients, rhs)
    np.testing.assert_allclose(solutions, np.broadcast_to(expected, rhs.shape), rtol=1e-12, atol=1e-12)


def test_native_root_sensitivity_matches_injection_difference():
    network = TransmissionNetwork.create(transmission_linear_solver="native_lu")
    solver = network.solver
    p, q = network.specified_power()

    def slack_power(scale, guess):
        return network.solve_pf(
            p * scale, q * scale, initial_angle_rad=solver.Theta_base + guess,
            convergence_tolerance=1e-9,
        ).substation_p_kW / 1e5

    scales = jnp.asarray([[0.99, 1.], [1.01, 1.02]])
    guesses = jnp.asarray([[0.005, 0.012], [-0.01, -0.022]])
    gradients, start_gradients = jax.jit(jax.vmap(jax.vmap(
        jax.grad(slack_power, argnums=(0, 1))
    )))(scales, guesses)
    difference = (slack_power(1.001, 0.) - slack_power(0.999, 0.)) / 0.002
    np.testing.assert_allclose(gradients[0, 1], difference, rtol=3e-3)
    np.testing.assert_array_equal(start_gradients, np.zeros((2, 2)))


@pytest.mark.parametrize("backend", ["native_lu", "vendor"], ids=["native", "platform_direct"])
def test_converged_member_does_not_factor_a_singular_default(backend):
    if backend == "vendor":
        backend = "sparsax_klu" if jax.default_backend() == "cpu" else "spineax_cudss"
        if backend == "spineax_cudss":
            try:
                load_spineax_cudss()
            except (ImportError, RuntimeError) as error:
                pytest.skip(str(error))
    # Unit conductance with fixed magnitudes gives P(theta) = 1 - cos(theta).
    # The unused default guess has J(0) = 0, and both supplied starts are valid.
    target = 0.30
    p = np.array([0., 1. - np.cos(target)], dtype=np.float64)
    q = np.zeros_like(p)
    solver = TransmissionNRSparse(
        sp.csr_matrix([[1., -1.], [-1., 1.]]), p, q, [0], [1], [],
        np.ones(2), np.zeros(2), linear_solver=backend,
    )
    angles = jnp.array([[0., target], [0., 0.35]])
    def solve(guess):
        return solver.solve_with_state(p, q, initial_angle_rad=guess, convergence_tolerance=1e-12)[:4]

    _, roots, residuals, counts = jax.jit(jax.vmap(solve))(angles)
    np.testing.assert_array_equal(counts, [0, 4])
    np.testing.assert_allclose(roots[:, 1], target, atol=1e-12)
    assert np.max(residuals) < 1e-12


def test_compensated_network_resumes_from_rejected_bus_pivot():
    # At a flat start these two equal, opposite branch susceptances cancel the
    # first PV diagonal. The two coupled equations still have an invertible J.
    n = 150
    buses = np.arange(n)
    upstream = np.r_[0, 1, np.zeros(n - 3, np.int32)]
    downstream = np.r_[1, 2, buses[3:]]
    weight = np.ones(n - 1)
    weight[0] = -1.
    ybus = -1j * sp.csr_matrix((
        np.r_[weight, weight, -weight, -weight],
        (np.r_[upstream, downstream, upstream, downstream], np.r_[upstream, downstream, downstream, upstream]),
    ), shape=(n, n))
    root = 0.02 * np.sin(buses)
    root[:3] = [0., 0.05, 0.10]
    phasor = np.exp(1j * root)
    power = phasor * np.conj(ybus @ phasor)
    solver = TransmissionNRSparse(
        ybus, power.real, power.imag, [0], buses[1:], [], np.ones(n), np.zeros(n), linear_solver="native_lu",
    )
    guesses = jnp.stack((jnp.zeros(n), jnp.asarray(root)))
    def solve(angle, cap):
        def member(a):
            return solver.solve_with_state(power.real, power.imag, initial_angle_rad=a, max_iterations=cap,
                                           convergence_tolerance=1e-12)[:4]
        return jax.vmap(member)(angle)

    _, first, _, counts = solve(guesses, 1)
    np.testing.assert_array_equal(counts, [1, 0])
    # Exact first Newton step on the compensated two-edge path.
    np.testing.assert_allclose(first[0, 1], np.sin(0.05), atol=1e-12)
    _, angles, residual, counts = solve(guesses, 8)
    np.testing.assert_array_equal(counts, [3, 0])
    np.testing.assert_allclose(angles, np.broadcast_to(root, angles.shape), atol=1e-12)
    assert np.max(residual) < 1e-12
