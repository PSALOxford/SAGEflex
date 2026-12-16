"""Fixed feeder solves, their ordinary complex transpose, and public root gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from sageflex.networks import DistributionNetwork
from sageflex.networks.admittance_pivots import physical_pivots
from sageflex.networks.fixed_admittance import factor_admittance
from sageflex.networks.native_lu import SparseLU


@pytest.mark.parametrize("diagonal", [0., .03, 2.])
def test_sparse_complex_solve_and_transpose_with_independent_rhs(diagonal):
    # The near-permutation is well conditioned even when its interior pivots
    # are singular or suffer severe cancellation. The full equations certify it.
    with jax.enable_x64(True):
        n = 91
        rows = np.arange(n)
        weights = np.exp(.4j * np.cos(.17 * rows))
        matrix = sparse.csr_matrix((weights, (rows, (rows + 1) % n)), shape=(n, n))
        matrix = (matrix + diagonal * (1 + .19j) * sparse.eye(n)).tocsr()
        solve = factor_admittance(matrix, domain_size=6, core_size=8)
        rng = np.random.default_rng(3211)
        rhs = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
        rhs[0] = 0
        rhs[1, ::2] = 0
        reference = splu(matrix.tocsc())
        def both(b):
            x, pullback = jax.vjp(solve, b)
            return x, pullback(b)[0]
        x, transpose = jax.jit(jax.vmap(both))(rhs)
        np.testing.assert_allclose(x, reference.solve(rhs.T).T, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(transpose, reference.solve(rhs.T, trans="T").T, atol=2e-10, rtol=2e-10)


def test_complex_admittance_with_a_three_cycle_in_the_final_pivots():
    """Check the voltage and its pullback when the pivot order differs from its inverse."""
    with jax.enable_x64(True):
        lower = np.array([[1, 0, 0], [.125j, 1, 0], [-.125, .25 + .125j, 1]])
        upper = np.array([[1, .5 + .25j, 1], [0, 1, .5j], [0, 0, 1e-9]])
        core = (lower @ upper)[[1, 2, 0]]
        interior = np.eye(3) + np.ones((3, 3))
        right = np.full((3, 3), .125j)
        left = np.full((3, 3), .25)
        # Eliminating the first three conductors gives the prescribed Schur complement.
        boundary = core + left @ np.linalg.solve(interior, right)
        admittance = np.block([[interior, right], [left, boundary]])
        solve = factor_admittance(sparse.csr_matrix(admittance), domain_size=3, core_size=3)
        current = jnp.array([1j, 2, -.5j, .3, .7j, -1.])
        voltage, pullback = jax.vjp(solve, current)
        for matrix, solution in ((admittance, voltage), (admittance.T, pullback(current)[0])):
            mismatch = np.abs(matrix @ solution - current)
            scale = np.abs(matrix) @ np.abs(solution) + np.abs(current)
            assert np.all(mismatch <= 1e-11 * scale)


@pytest.mark.parametrize("core_size", [5, 33])
def test_scaled_feeder_transpose_checks_each_equation_for_each_load(core_size):
    with jax.enable_x64(True):
        rng = np.random.default_rng(3)
        n = 33
        feeder = sparse.diags([-.31 + .16j, 1.1 + .21j, .18 + .29j], [-1, 0, 1], shape=(n, n))
        row_scale = sparse.diags(10. ** rng.uniform(-3, 3, n))
        column_scale = sparse.diags(10. ** rng.uniform(-3, 3, n))
        admittance = (row_scale @ feeder @ column_scale).tocsr()
        voltage = rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))
        # Zero voltages in the second solution expose row errors hidden by a global norm.
        voltage[1, :n // 2] = 0
        transpose = admittance.T.tocsr()
        rhs = (transpose @ voltage.T).T
        # Cover both a Schur reduction and a system that fits in the dense core.
        solve = factor_admittance(admittance, domain_size=4, core_size=core_size)
        solve_transpose = jax.linear_transpose(solve, jnp.zeros(n, dtype=jnp.complex128))
        solution, = jax.jit(jax.vmap(solve_transpose))(rhs)
        x = np.asarray(solution).T
        residual = np.abs(rhs.T - transpose @ x)
        scale = np.abs(rhs.T) + abs(transpose) @ np.abs(x)
        assert np.all(residual <= 1e-11 * scale)


def test_irregular_admittance_with_mixed_pivots_and_permuted_conductors():
    # A lightly grounded ring needs delayed pivots. The attached unequal
    # branches have stable interiors and different complex coefficients.
    with jax.enable_x64(True):
        rng = np.random.default_rng(185)
        size = 147
        ring = np.arange(49)
        tail = np.arange(49, size)
        parent = tail - 1
        # One junction connects branches of unequal lengths and admittances.
        branch_starts = np.cumsum(np.r_[0, rng.integers(3, 8, size=20)])
        parent[branch_starts[branch_starts < len(tail)]] = 0
        matrix = sparse.coo_matrix((
            np.r_[np.full(len(ring), 1e-17), 1.2 + .4j * np.cos(ring),
                  3. + rng.random(len(tail)), .2 + .3j * rng.random(len(tail)),
                  -.1j * rng.random(len(tail))],
            (np.r_[ring, ring, tail, tail, parent],
             np.r_[ring, (ring + 1) % len(ring), tail, parent, tail])),
            shape=(size, size)).tocsr()
        permutation = rng.permutation(size)
        matrix = matrix[permutation][:, permutation]
        reference = splu(matrix.tocsc())
        solve = factor_admittance(matrix, domain_size=8, core_size=16)
        loads = rng.normal(size=(2, 3, size)) + 1j * rng.normal(size=(2, 3, size))
        loads[0, 0, ::2] = 0

        def both(load):
            voltage, pullback = jax.vjp(solve, load)
            return voltage, pullback(load)[0]

        voltage, transpose = jax.jit(jax.vmap(jax.vmap(both)))(loads)
        columns = loads.reshape(-1, size).T
        np.testing.assert_allclose(voltage, reference.solve(columns).T.reshape(loads.shape), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(transpose, reference.solve(columns, trans='T').T.reshape(loads.shape),
                                   rtol=1e-10, atol=1e-10)


def test_wide_nested_feeder_batch_solves_independent_loads_and_cotangents():
    with jax.enable_x64(True):
        rng = np.random.default_rng(907)
        n = 193
        y = sparse.diags([-.4 + .2j, 2.5 + .1j * rng.normal(size=n), .12 - .35j],
                         [-1, 0, 1], shape=(n, n), format="csr")
        permutation = rng.permutation(n)
        y = y[permutation][:, permutation]
        solve = jax.vmap(jax.vmap(factor_admittance(y, domain_size=16, core_size=32)))
        shape = (16, 32, n)
        loads = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        cotangents = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        loads[0, 0] = 0

        @jax.jit
        def forward_and_reverse(rhs, cotangent):
            voltage, pullback = jax.vjp(solve, rhs)
            return voltage, pullback(cotangent)[0]

        voltage, adjoint = forward_and_reverse(loads, cotangents)
        reference = splu(y.tocsc())
        for matrix, rhs, answer, trans in ((y, loads, voltage, "N"), (y.T, cotangents, adjoint, "T")):
            columns = rhs.reshape(-1, n).T
            x = np.asarray(answer).reshape(-1, n).T
            np.testing.assert_allclose(x, reference.solve(columns, trans=trans), rtol=1e-11, atol=1e-12)
            assert np.all(np.abs(columns - matrix @ x) <= 1e-11 * (np.abs(columns) + abs(matrix) @ np.abs(x)))


def test_reused_adjoint_factors_check_the_second_rhs_at_each_operating_point():
    with jax.enable_x64(True):
        block = np.array([[4., 1., 0.], [1., 3., -.5], [0., -.5, 2.]])
        regular = sparse.block_diag((block, sparse.eye(145)), format="csr")
        regular.eliminate_zeros()
        fragile = regular.copy()
        fragile[0, 0] = 1e-18
        rows, columns = regular.nonzero()
        dimension = regular.shape[0]
        refactor = SparseLU.from_pattern(rows, columns, np.arange(dimension)).prepare_repeated_rhs()
        initial = np.ones(dimension)
        initial[:3] = 0.
        correction = np.linspace(.75, 1.5, dimension)
        correction[:3] = [1.25, .875, -.375]
        def solve_pair(coefficients, rhs):
            solve = refactor(coefficients)
            first = solve(rhs)
            # The first RHS vanishes in the fragile block. Its correction needs wider pivots.
            products = coefficients * (first[3] * correction[columns])
            residual = jax.ops.segment_sum(products, rows, num_segments=dimension, indices_are_sorted=True)
            return first, solve(residual)
        coefficients = np.stack([regular.data, fragile.data])
        rhs = np.stack([regular @ initial, fragile @ initial])
        first, second = jax.jit(jax.vmap(solve_pair))(coefficients, rhs)
        np.testing.assert_allclose(first, np.broadcast_to(initial, rhs.shape), atol=1e-12)
        np.testing.assert_allclose(second, np.broadcast_to(correction, rhs.shape), rtol=1e-12, atol=1e-12)


def test_shared_junction_factors_preserve_physical_rows_with_cancelling_loads():
    with jax.enable_x64(True):
        count = 11
        n = 1 + count * 3
        y = np.zeros((n, n), dtype=np.complex128)
        y[0, 0] = 4. + .11j
        block = np.array([[1. + .1j, -.67 + .2j, 0], [.01j, 1.3 - .03j, .4j], [0, 0, .85]])
        for k in range(count):
            node = 1 + 3*k + np.arange(3)
            y[np.ix_(node, node)] = block
            y[0, node[0]], y[node[0], 0] = .27 + .1j, .22 - .03j
        # Two exceptional ports differ in opposite directions.
        y[0, -3] *= .7
        y[-6, 0] *= .6
        rng = np.random.default_rng(73134)
        voltage = rng.normal(size=(6, n)) + 1j*rng.normal(size=(6, n))
        large = np.arange(n) % 3 != 1
        large[0] = False
        voltage[:, large] *= np.logspace(4, 14, len(voltage))[:, None]
        permutation = np.roll(np.arange(n), 8)
        y = y[permutation][:, permutation]
        voltage = voltage[:, permutation]
        solve = factor_admittance(sparse.csr_matrix(y), domain_size=4, core_size=3)
        tsolve = jax.linear_transpose(solve, jnp.zeros(n, jnp.complex128))
        for matrix, fn in ((y, solve), (y.T, lambda b: tsolve(b)[0])):
            b = voltage @ matrix.T
            x = np.asarray(jax.jit(jax.vmap(fn))(b))
            residual = np.abs(b - x @ matrix.T)
            scale = np.abs(b) + np.abs(x) @ np.abs(matrix.T)
            assert np.max(residual / scale) <= 1e-11


def test_repeated_branches_with_distinct_currents_and_directed_couplings():
    # One common bus joins five equal branches and one additional conductor.
    # The reduced solve must retain both voltages for each current vector.
    with jax.enable_x64(True):
        branches = np.arange(1, 46).reshape(5, 9)
        y = np.eye(47, dtype=complex) * (3 + .2j)
        y[branches[:, :-1], branches[:, 1:]] = -.4 + .1j
        y[branches[:, 1:], branches[:, :-1]] = -.2 - .3j
        y[0, branches[:, 0]] = -.6 + .2j
        y[branches[:, 0], 0] = -.5 - .1j
        y[0, -1], y[-1, 0] = -.15j, .25j
        solve = factor_admittance(sparse.csr_matrix(y), domain_size=6, core_size=12)
        rng = np.random.default_rng(741)
        currents = rng.normal(size=(3, 47)) + 1j * rng.normal(size=(3, 47))
        weights = rng.normal(size=(3, 47)) + 1j * rng.normal(size=(3, 47))
        voltages, pullback = jax.vjp(jax.jit(jax.vmap(solve)), currents)
        np.testing.assert_allclose(voltages, np.linalg.solve(y, currents.T).T, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(pullback(weights)[0], np.linalg.solve(y.T, weights.T).T, rtol=1e-11, atol=1e-12)


def test_full_physical_recovery_pivots_on_nonsymmetric_complex_rows():
    with jax.enable_x64(True):
        n = 93
        rng = np.random.default_rng(344)
        y = sparse.random(n, n, density=4/n, rng=rng, format="csr").astype(complex)
        y.data *= 1 + 1j*rng.random(y.nnz)
        y += sparse.csr_matrix((np.full(n, 2.), (rng.permutation(n), np.arange(n))), shape=(n, n))
        y.sort_indices()
        yt = y.T.tocsr()
        pivots = physical_pivots(y, yt)
        assert pivots is not None
        b = rng.normal(size=(3, n)) + 1j*rng.normal(size=(3, n))
        for matrix, solve in zip((y, yt), pivots, strict=True):
            x = jax.jit(jax.vmap(solve))(b)
            np.testing.assert_allclose(x, splu(matrix.tocsc()).solve(b.T).T, rtol=1e-11, atol=1e-11)


def test_physical_matrix_recovers_when_group_scaling_rounds_a_pivot_to_zero():
    with jax.enable_x64(True):
        count = 8
        y = np.eye(count + 1, dtype=np.complex128)
        y[0, 0] = np.sqrt(count)**2
        y[0, 1:] = y[1:, 0] = 1.
        # The rounded pair of sqrt(count) couplings makes the quotient singular.
        assert y[0, 0] != count
        solve = factor_admittance(sparse.csr_matrix(y), domain_size=4, core_size=3)
        b = np.arange(count + 1) + 1j*np.arange(count, -1, -1)
        x = np.asarray(jax.jit(solve)(b))
        assert np.all(np.abs(b - y @ x) <= 1e-11 * (np.abs(b) + np.abs(y) @ np.abs(x)))


def test_native_mapped_feeder_stops_each_load_at_its_own_iteration():
    network = DistributionNetwork.create(
        network_name="4Bus-DY-Bal", distribution_power_flow="implicit_zbus",
        distribution_linear_solver="native_lu",
    )
    feeder = network.feeder

    def checked(scale):
        voltage, *_, steps = feeder.pf_model.zbus_pf_jax(
            S_PQ_wye=scale * feeder.base_sw, S_PQ_del=feeder.base_sd,
        )
        return jnp.abs(voltage[3:]) / feeder.bus_voltage_base_V, steps

    def solve(scale):
        flow = network.solve_pf(wye_load_kVA=scale * feeder.base_sw / 1000)
        return flow.measurements.bus_voltage_pu, flow.status

    # The lower load converges on an even iteration and the higher one on an odd iteration.
    scales = jnp.array([0.5, 1.0], dtype=jnp.float64)
    expected, steps = jax.jit(jax.vmap(checked))(scales)
    actual, status = jax.jit(jax.vmap(solve))(scales)
    assert bool(status.converged.all())
    np.testing.assert_array_equal(status.iterations, steps)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("case", ["ieee13", "ieee8500"])
def test_native_public_feeder_root_and_load_gradient(case):
    compact = case == "ieee8500"
    network = DistributionNetwork.create(network_name=case, distribution_power_flow="implicit_zbus",
                                         distribution_linear_solver="native_lu",
                                         feeder_base_load_scale=.2 if compact else 1.)
    wye, delta = network.feeder.base_sw / 1000, network.feeder.base_sd / 1000
    port = int(np.argmax(np.abs(np.asarray(delta)))) if not compact else 0
    def solve(scale):
        # Vary a single AB/BC/CA port in the ABC model and wye demand in the compact model.
        return (network.solve_pf(wye_load_kVA=wye * scale) if compact else
                network.solve_pf(wye_load_kVA=wye, delta_load_kVA=delta.at[port].multiply(scale)))
    def objective(scale):
        flow = solve(scale)
        voltage = flow.measurements.bus_voltage_pu[network.feeder.energised_phase_indices]
        return flow.substation_p_kW / 1000 + .1 * jnp.mean(voltage)
    solved = solve(1.)
    assert bool(solved.status.converged)
    if compact:
        reference = network.feeder.pf_model.case
        np.testing.assert_allclose(solved.measurements.bus_voltage_pu,
                                   np.abs(reference["reference_voltage_pu"][3:]), atol=5e-5)
        np.testing.assert_allclose(solved.measurements.line_current_A,
                                   np.abs(reference["reference_branch_current_A"]), atol=3e-4, rtol=3e-4)
    scales = jnp.array([.98, 1.02], dtype=jnp.float64)
    derivative = jax.jit(jax.vmap(jax.grad(objective)))(scales)
    values = jax.jit(jax.vmap(objective))
    difference = (values(scales + .005) - values(scales - .005)) / .01
    np.testing.assert_allclose(derivative, difference, rtol=3e-3, atol=1e-4)


@pytest.mark.parametrize("branches, length", [(36, 2), (1, 150), (6, 24)])
def test_bordered_kcl_uses_each_operating_point_and_recovers_a_singular_interior(branches, length):
    from sageflex.networks.distribution_jacobian import make_distribution_adjoint

    # The longer repeated branches require elimination before the junction solve.
    n = 2 + branches * length
    admittance = np.diag(np.r_[6., np.full(n - 1, 2. + 0j)])
    chains = np.arange(1, n - 1).reshape(branches, length)
    first = chains[:, :-1].ravel()
    second = first + 1
    # The same complex graph can have different real sparsity in each domain.
    imaginary = np.linspace(0., .2, len(first))
    admittance[first, second] = -.3 + 1j * imaginary
    admittance[second, first] = -.2 - 2j * imaginary
    contacts = chains[:, 0]
    coupling = imaginary[:branches]
    admittance[0, contacts], admittance[contacts, 0] = -.07 + 1j * coupling, -.12 - 1j * coupling
    admittance[0, -1], admittance[-1, 0] = -.09 + .03j, -.12 - .02j
    solve, _ = make_distribution_adjoint(
        sparse.csr_matrix(admittance), lambda v, s: -jnp.conj(s / v),
        phases_per_block=1, linear_solver="native_lu",
    )
    voltage = np.stack((np.ones(n, complex), np.linspace(.95, 1.02, n) + 1j * np.linspace(-.1, .1, n)))
    power = np.stack((np.full(n, .03 + .02j), np.linspace(.001, .04, n) + .04j))
    power[0, -1] = 2.  # The real local pivot vanishes. The coupled KCL remains invertible.
    rhs = np.random.default_rng(4).normal(size=(2, 2 * n))
    jacobians = []
    for v, s in zip(voltage, power, strict=True):
        derivative = np.diag(np.conj(s / v**2))
        jacobians.append(np.block([
            [admittance.real - derivative.real, -admittance.imag - derivative.imag],
            [admittance.imag - derivative.imag, admittance.real + derivative.real],
        ]))
    def transpose(v, s, b, jacobian):
        return solve(lambda x: jacobian.T @ x, b, jnp.concatenate((v.real, v.imag)),
                     s, None, (jnp.asarray(True), None))
    with jax.enable_x64(True):
        answer = jax.jit(jax.vmap(transpose))(voltage, power, rhs, np.stack(jacobians))
        # Two load vectors share each operating point, including the singular interior.
        nested = jax.vmap(jax.vmap(transpose), in_axes=(None, None, 0, None))
        paired = jax.jit(nested)(voltage, power, np.stack((rhs, -rhs)), np.stack(jacobians))
    reference = np.stack([np.linalg.solve(a.T, b) for a, b in zip(jacobians, rhs, strict=True)])
    np.testing.assert_allclose(answer, reference, rtol=1e-10, atol=2e-9)
    np.testing.assert_allclose(paired, np.stack((reference, -reference)), rtol=1e-10, atol=2e-9)


def test_abc_kcl_recovers_a_singular_phase_in_an_invertible_bus():
    from sageflex.networks.distribution_jacobian import make_distribution_adjoint
    from sageflex.networks.Network_3ph_pf_jax import _calc_current_injections

    buses = 41
    n = 3 * buses
    chain = 2 * np.eye(buses) - np.eye(buses, k=1) - np.eye(buses, k=-1)
    admittance = np.kron(chain, np.eye(3) + .125) * (1 - .25j)
    voltage = np.tile(np.exp(2j * np.pi * np.arange(3) / 3), buses)
    power = np.full((2, n), .0001 + .0002j)
    # At V_A = 1 this cancels the first real column of the phase A pivot.
    # Mutual admittances keep the full six-coordinate bus block invertible.
    power[1, 0] = np.conj(admittance[0, 0])
    rhs = np.random.default_rng(4).normal(size=(2, 2 * n))
    jacobians = []
    for s in power:
        derivative = np.diag(np.conj(s / voltage**2))
        jacobians.append(np.block([
            [admittance.real - derivative.real, -admittance.imag - derivative.imag],
            [admittance.imag - derivative.imag, admittance.real + derivative.real],
        ]))
    with jax.enable_x64(True):
        solve, _ = make_distribution_adjoint(
            sparse.csr_matrix(admittance), _calc_current_injections,
            phases_per_block=3, linear_solver="native_lu",
        )
        root = jnp.asarray(np.r_[voltage.real, voltage.imag])

        def transpose(s, b, jacobian):
            return solve(lambda x: jacobian.T @ x, b, root, (s, jnp.zeros_like(s)),
                         None, (jnp.asarray(True), None))

        answer = jax.jit(jax.vmap(transpose))(power, rhs, np.stack(jacobians))
    reference = np.stack([np.linalg.solve(a.T, b) for a, b in zip(jacobians, rhs, strict=True)])
    np.testing.assert_allclose(answer, reference, rtol=1e-10, atol=2e-9)
