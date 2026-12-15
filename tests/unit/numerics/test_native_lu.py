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


@pytest.fixture(scope="module", autouse=True)
def power_flow_precision():
    """Construct the test inputs in FP64 even before the first network exists."""
    with jax.enable_x64(True):
        yield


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


def test_small_solve_applies_row_exchanges_to_the_load_and_its_adjoint():
    """Check the correction and load sensitivity for two different pivot orders."""
    matrix = np.array([[0., 2., 1.], [1., 1., 3.], [4., 0., 2.]])
    systems = np.stack((matrix, matrix.T))
    rows, columns = np.indices(matrix.shape).reshape(2, -1)
    plan = SparseLU.from_pattern(rows, columns, np.arange(3))
    loads = jnp.array([[.5, -1., .75], [2., .25, -3.]], jnp.float64)
    weights = jnp.array([1., -.25, .5], jnp.float64)
    solve = jax.jit(jax.vmap(plan.solve))
    corrections, pullback = jax.vjp(lambda b: solve(systems.reshape(2, -1), b), loads)
    (sensitivities,) = pullback(jnp.broadcast_to(weights, loads.shape))
    for a, b, x, g in zip(systems, loads, corrections, sensitivities, strict=True):
        np.testing.assert_allclose(a @ x, b, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(a.T @ g, weights, atol=1e-12, rtol=1e-12)


def test_singular_section_preserves_the_solution_of_the_coupled_system():
    """One section needs a pivot from the shared bus in only one batch member."""
    # Two regions share one bus. Each bus has a leaf.
    d = 40
    core = sp.block_diag((np.ones((19, 19)), np.ones((20, 20)), np.ones((1, 1)))).toarray()
    core[-1, :] = core[:, -1] = 1.
    core[0, -1] = core[-1, 0] = 2.
    core += d * np.eye(d)
    # After leaf elimination the first two rows differ only at the shared bus.
    core[0, :19] = core[1, :19]
    core[:19, 0] = core[:19, 1]
    identity = np.eye(d)
    coupled = np.block([[core + identity, identity], [identity, identity]])
    rows, columns = np.nonzero(coupled)
    plan = SparseLU.from_pattern(rows, columns, np.arange(2 * d))
    systems = np.stack((coupled + np.eye(2 * d), coupled))
    expected = np.linspace(-0.5, 0.25, 2 * d)
    rhs = systems @ expected
    actual = jax.jit(jax.vmap(plan.solve))(systems[:, rows, columns], rhs)
    np.testing.assert_allclose(actual, np.broadcast_to(expected, rhs.shape), rtol=1e-11, atol=1e-11)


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


@pytest.mark.parametrize("n", [3, 150], ids=["dense_row_exchange", "sparse_rejected_pivot"])
def test_compensated_network_resumes_from_rejected_bus_pivot(n):
    # At a flat start these two equal, opposite branch susceptances cancel the
    # first PV diagonal. The two coupled equations still have an invertible J.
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

    # At the default start, dense LU must swap rows. The sparse solve
    # must reject the singular bus pivot. Both give the same first step.
    loads = jnp.stack((power, jnp.zeros_like(power)))
    _, cached, _, counts = solver.solve_batch(
        loads.real, loads.imag, max_iterations=1, use_vmap=True, convergence_tolerance=1e-12,
    )
    np.testing.assert_array_equal(counts, [1, 0])
    np.testing.assert_allclose(cached[0], first[0], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(cached[1], np.zeros(n))

    _, angles, residual, counts = solve(guesses, 8)
    np.testing.assert_array_equal(counts, [3, 0])
    np.testing.assert_allclose(angles, np.broadcast_to(root, angles.shape), atol=1e-12)
    assert np.max(residual) < 1e-12


@pytest.mark.parametrize("shape", [(2, 2), (8, 8), (32, 64)])
def test_nested_batch_voltage_and_adjoint_on_a_series_path(shape):
    """Check end voltage and its derivative with dense LU and both sparse pivot layouts."""
    # Each of 32 identical lines has admittance 1 - 2j. Only the last bus
    # draws power. Its voltage is real and satisfies V (1 - V) = load.
    n = 33
    incidence = sp.diags([1., -1.], [0, 1], shape=(n - 1, n))
    ybus = (1 - 2j) * (incidence.T @ incidence)
    p = jnp.zeros(n).at[-1].set(-1. / (n - 1))
    solver = TransmissionNRSparse(ybus, p, 2 * p, 0, [], np.arange(1, n), linear_solver="native_lu")

    def end_voltage(load):
        voltage, _, residual, _, _ = solver.solve_with_state(load * p, 2 * load * p, convergence_tolerance=1e-12)
        return voltage[-1], residual

    sensitivity = jax.value_and_grad(end_voltage, has_aux=True)
    loads = jnp.linspace(0., .15, np.prod(shape)).reshape(shape)
    (voltage, residual), gradient = jax.jit(jax.vmap(jax.vmap(sensitivity)))(loads)
    discriminant = np.sqrt(1 - 4 * loads)
    assert np.max(residual) < 1e-12
    np.testing.assert_allclose(voltage, (1 + discriminant) / 2, rtol=1e-9)
    np.testing.assert_allclose(gradient, -1 / discriminant, rtol=1e-9)


def test_mixed_pv_pq_voltage_and_sensitivity():
    """PV buses keep their magnitudes while all non-slack angles vary."""
    n = 65
    incidence = sp.diags([1., -1.], [0, 1], shape=(n - 1, n))
    ybus = (1 - 2j) * (incidence.T @ incidence)
    pv = np.arange(3, n, 3)
    pq = np.setdiff1d(np.arange(1, n), pv)
    solver = TransmissionNRSparse(ybus, np.zeros(n), np.zeros(n), 0, pv, pq)
    admittance = jnp.asarray(ybus.toarray())
    distance = jnp.linspace(0., 1., n)

    def objective(scale):
        # The last bus is PQ. Its magnitude is 1 - scale and its angle is scale.
        angle = scale * distance
        voltage = (1 - angle.at[pv].set(0.)) * jnp.exp(1j * angle)
        power = voltage * jnp.conj(admittance @ voltage)
        vm, va, residual, *_ = solver.solve_with_state(power.real, power.imag, convergence_tolerance=1e-12)
        return vm[-1] - va[-1], residual

    scales = jnp.linspace(0., .02, 6).reshape(2, 3)
    evaluate = jax.vmap(jax.vmap(jax.value_and_grad(objective, has_aux=True)))
    (values, residuals), gradients = jax.jit(evaluate)(scales)
    assert np.max(residuals) < 1e-12
    np.testing.assert_allclose(values, 1 - 2 * scales, atol=1e-9, rtol=0)
    np.testing.assert_allclose(gradients, -2., atol=1e-9, rtol=0)


def test_metis_transmission_forward_and_adjoint_across_batch_sizes():
    """Compare mapped and unmapped PF sensitivities on a mesh that triggers METIS."""
    pytest.importorskip("pymetis")
    side = 21
    buses = np.arange(side**2).reshape(side, side)
    nbus = buses.size
    row = np.r_[buses[:, :-1].ravel(), buses[:-1].ravel()]
    col = np.r_[buses[:, 1:].ravel(), buses[1:].ravel()]
    links = sp.csr_matrix((np.full(len(row), .8 - 4j), (row, col)), shape=(nbus, nbus))
    links += links.T
    ybus = sp.diags(np.asarray(links.sum(axis=1)).ravel()) - links
    pq = np.arange(1, nbus)
    p = jnp.full(nbus, -2e-5)
    q = jnp.full(nbus, -1e-5)
    solver = TransmissionNRSparse(ybus, p, q, 0, [], pq, linear_solver="native_lu")
    assert solver._solve_jacobian != solver.native_lu.solve
    weights = jnp.linspace(.5, 1.5, nbus) / nbus

    def objective(scale):
        voltage, _, residual, _, _ = solver.solve_with_state(p * scale, q, convergence_tolerance=1e-10)
        return jnp.dot(voltage, weights), residual

    value_gradient = jax.value_and_grad(objective, has_aux=True)
    scalar = jax.jit(value_gradient)
    (base, residual), derivative = scalar(1.)
    assert residual < 1e-10
    step = 1e-3
    estimate = (objective(1. + step)[0] - objective(1. - step)[0]) / (2 * step)
    np.testing.assert_allclose(derivative, estimate, rtol=2e-6, atol=1e-10)
    # At a flat start with no shunts, the first correction satisfies
    # Y_PQ (delta V + j delta theta) = conj(S_PQ) with a fixed slack.
    injections = p * jnp.linspace(.5, 1.5, nbus)
    first_vm, first_va, _, count, _ = solver.solve_with_state(injections, q, max_iterations=1, damping=1.)
    change = sp.linalg.spsolve(ybus[pq][:, pq], np.asarray(injections - 1j * q)[pq])
    assert count == 1
    np.testing.assert_allclose(first_vm[pq] - 1 + 1j * first_va[pq], change, atol=1e-12, rtol=1e-10)

    # A wider batch also exercises compact assembly of the parent fronts.
    for shape in ((1,), (1, 2), (100,)):
        mapped = value_gradient
        for _ in shape:
            mapped = jax.vmap(mapped)
        scales = np.linspace(1., 1.1, np.prod(shape)).reshape(shape)
        (values, residuals), gradients = jax.jit(mapped)(scales)
        assert np.all(residuals < 1e-10)
        for s, v, g in zip(scales.flat, np.ravel(values), np.ravel(gradients), strict=True):
            (expected, _), grad = scalar(s)
            np.testing.assert_allclose([v, g], [expected, grad], rtol=1e-10, atol=1e-11)


def test_native_transmission_install_without_pymetis(monkeypatch):
    """A sparse network can still use bus elimination on a platform without a METIS wheel."""
    import sys

    monkeypatch.setitem(sys.modules, "pymetis", None)
    buses = np.arange(160)
    # A dense bus graph triggers the METIS criterion when the binding is installed.
    matrix = sp.csr_matrix(np.eye(len(buses)) * 2 + np.full((len(buses), len(buses)), 0.001))
    rows, columns = matrix.nonzero()
    lu = SparseLU.from_pattern(rows, columns, buses)
    assert lu.transmission_solve == lu.solve
    expected = np.linspace(-1, 1, len(buses))
    actual = lu.transmission_solve(jnp.asarray(matrix.data), jnp.asarray(matrix @ expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_compensated_pq_bus_retains_local_power_derivatives():
    # A shunt cancels the PQ self admittance. The remaining branch gives
    # S = -2j V, so |V| = sqrt(P^2 + Q^2) / 2 even when Y_ii is absent.
    y = sp.csr_matrix([[-2j, 2j], [2j, 0j]])
    p = jnp.array([0.0, 0.56])
    q = jnp.array([0.0, -1.92])
    solver = TransmissionNRSparse(y, p, q, 0, [], [1], Theta_init=[0.0, np.arctan2(0.28, 0.96)])

    def voltage(injection):
        vm, _, _, _, _ = solver.solve_with_state(p.at[1].set(injection), q)
        return vm[1]

    magnitude, gradient = jax.jit(jax.value_and_grad(voltage))(p[1])
    np.testing.assert_allclose([magnitude, gradient], [1.0, 0.14], atol=1e-12, rtol=1e-12)
