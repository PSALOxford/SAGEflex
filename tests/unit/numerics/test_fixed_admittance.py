"""Fixed feeder solves, their ordinary complex transpose, and public root gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from sageflex.networks import DistributionNetwork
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
