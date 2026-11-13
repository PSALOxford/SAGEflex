"""Public CPU sparse-direct roots, derivatives and JAX composition."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.networks import DistributionNetwork, TransmissionNetwork


@pytest.fixture(autouse=True)
def cpu_sparse_backend():
    if jax.default_backend() != "cpu":
        pytest.skip("sparsax_klu is a CPU backend.")


def test_direct_solve_static_controls_and_dynamic_network_parameters():
    transmission = TransmissionNetwork.create(transmission_linear_solver="sparsax_klu")
    limited = transmission.solve_pf(max_iterations=1)
    accurate = transmission.solve_pf(convergence_tolerance=1e-8)
    assert not bool(limited.status.converged)
    assert int(limited.status.iterations) == 1
    assert bool(accurate.status.converged)
    assert float(accurate.status.residual) <= 1e-8

    distribution = DistributionNetwork.create(
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver="sparsax_klu",
    )

    def import_power(load_scale):
        scaled = distribution.replace(feeder=distribution.feeder.replace(
            base_sw=distribution.feeder.base_sw * load_scale,
            base_sd=distribution.feeder.base_sd * load_scale,
        ))
        return scaled.solve_pf().substation_p_kW

    gradient = jax.grad(import_power)(jnp.float64(1))
    difference = (import_power(1.001) - import_power(0.999)) / 0.002
    np.testing.assert_allclose(gradient, difference, rtol=2e-3)

    compiled = distribution.solve_pf()
    with jax.disable_jit():
        eager = distribution.solve_pf()
    assert bool(eager.status.converged)
    np.testing.assert_allclose(
        compiled.measurements.bus_voltage_pu, eager.measurements.bus_voltage_pu,
        rtol=2e-6, atol=2e-6,
    )


@pytest.mark.parametrize("case_name", ["case14", "case118", "case300"])
def test_cpu_direct_transmission_root_and_gradient(case_name):
    network = TransmissionNetwork.create(
        case_name=case_name, transmission_linear_solver="sparsax_klu",
    )
    p, q = network.specified_power()

    def solve(scale):
        return network.solve_pf(p * scale, q * scale)

    def objective(scale):
        return solve(scale).substation_p_kW / 1e6

    scales = jnp.asarray([[1.0, 1.01], [1.02, 1.03]], dtype=jnp.float64)
    solved = jax.jit(jax.vmap(jax.vmap(solve)))(scales)
    assert np.all(solved.status.converged)
    gradients = jax.jit(jax.vmap(jax.vmap(jax.grad(objective))))(scales)
    summed_gradients = jax.jit(jax.grad(
        lambda batch: jax.vmap(jax.vmap(objective))(batch).sum()
    ))(scales)
    np.testing.assert_allclose(gradients, summed_gradients, rtol=1e-9, atol=1e-9)
    difference = (objective(1.001) - objective(0.999)) / 0.002
    np.testing.assert_allclose(gradients[0, 0], difference, rtol=2e-3, atol=1e-7)

    # A finite iterate is not a converged root when the budget is exhausted.
    limited = jax.jit(lambda: network.solve_pf(p, q, max_iterations=1))()
    failed_gradient = jax.jit(jax.grad(lambda s: network.solve_pf(
        p * s, q * s, max_iterations=1,
    ).substation_p_kW))(jnp.float64(1))
    assert not bool(limited.status.converged)
    assert np.isnan(failed_gradient)


@pytest.mark.parametrize("network_name", ["ieee13", "ieee123", "4Bus-DY-Bal", "4Bus-YY-Bal-xfmr"])
def test_cpu_direct_distribution_matches_explicit_z_and_gradient(network_name):
    network = DistributionNetwork.create(
        network_name=network_name, distribution_power_flow="implicit_zbus",
        distribution_linear_solver="sparsax_klu",
    )
    reference = DistributionNetwork.create(network_name=network_name)
    wye = network.feeder.base_sw / 1000
    delta = network.feeder.base_sd / 1000

    def solve(scale):
        return network.solve_pf(wye_load_kVA=wye * scale, delta_load_kVA=delta * scale)

    def objective(scale):
        return solve(scale).substation_p_kW / 1000

    actual = jax.jit(solve)(jnp.float64(1))
    expected = jax.jit(reference.solve_pf)()
    assert bool(actual.status.converged) and bool(expected.status.converged)
    np.testing.assert_allclose(
        actual.measurements.bus_voltage_pu, expected.measurements.bus_voltage_pu,
        atol=2e-6, rtol=2e-6,
    )
    np.testing.assert_allclose(actual.substation_p_kW, expected.substation_p_kW, rtol=2e-6)
    gradient = jax.jit(jax.grad(objective))(jnp.float64(1))
    difference = (objective(1.001) - objective(0.999)) / 0.002
    np.testing.assert_allclose(gradient, difference, rtol=2e-3, atol=1e-7)


def test_cpu_direct_nested_batches_and_scan_keep_fixed_y_factors_usable():
    network = DistributionNetwork.create(
        network_name="ieee13", distribution_power_flow="implicit_zbus",
        distribution_linear_solver="sparsax_klu",
    )
    wye = network.feeder.base_sw / 1000
    delta = network.feeder.base_sd / 1000

    def objective(scale):
        solved = network.solve_pf(wye_load_kVA=wye * scale, delta_load_kVA=delta * scale)
        return solved.substation_p_kW / 1000

    scales = jnp.asarray([[0.95, 1.0], [1.02, 1.04]], dtype=jnp.float64)
    gradients = jax.jit(jax.vmap(jax.vmap(jax.grad(objective))))(scales)
    combined = jax.jit(jax.grad(
        lambda batch: jax.vmap(jax.vmap(objective))(batch).sum()
    ))(scales)
    np.testing.assert_allclose(gradients, combined, rtol=1e-9, atol=1e-9)

    def advance(total, scale):
        cost = jax.vmap(jax.vmap(objective))(scales * scale)
        return total + cost.sum(), cost

    total, costs = jax.jit(lambda: jax.lax.scan(
        advance, jnp.float32(0), jnp.linspace(0.99, 1.01, 80),
    ))()
    assert costs.shape == (80, 2, 2)
    assert np.isfinite(total) and np.all(np.isfinite(costs))
    # Forward-only calls and long scans must not invalidate the adjoint cache.
    after = jax.jit(jax.vmap(jax.vmap(jax.grad(objective))))(scales)
    np.testing.assert_allclose(after, gradients, rtol=1e-9, atol=1e-9)
