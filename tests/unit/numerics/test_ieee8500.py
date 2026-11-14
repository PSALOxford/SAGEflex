"""Original IEEE8500 physics, derivatives, and bus-level plotting."""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from sageflex.networks import DistributionNetwork
from sageflex.viz_tools import plot_network


@pytest.fixture(scope='module')
def ieee8500():
    return DistributionNetwork.create(
        network_name='ieee8500', num_meters=9, seed=42,
        feeder_base_load_scale=.2, distribution_power_flow='implicit_zbus',
        distribution_linear_solver='sparsax_klu' if jax.default_backend() == 'cpu' else 'spineax_cudss',
    )


def test_ieee8500_matches_frozen_opendss(ieee8500):
    solved = ieee8500.solve_pf()
    original = ieee8500.feeder.pf_model.case
    assert 'ieee8500' in DistributionNetwork.available_networks()
    assert solved.measurements.bus_voltage_pu.shape == (8538,)
    assert len(ieee8500.feeder.pf_model.bus_df) == 4876
    assert bool(solved.status.converged)
    np.testing.assert_allclose(solved.measurements.bus_voltage_pu,
                               np.abs(original['reference_voltage_pu'][3:]), atol=5e-5)
    np.testing.assert_allclose(solved.measurements.line_current_A,
                               np.abs(original['reference_branch_current_A']), atol=3e-4, rtol=3e-4)
    np.testing.assert_allclose([solved.substation_p_kW, solved.substation_q_kVAr],
                               original['reference_source_power_kVA'], atol=2e-3, rtol=1e-5)


def test_ieee8500_gradients_and_jax_batching(ieee8500):
    def objective(scale):
        solved = ieee8500.solve_pf(fixed_demand_scale=jnp.full(
            ieee8500.feeder.fixed_demand_indices.shape, scale, dtype=jnp.float32))
        voltage = solved.measurements.bus_voltage_pu[ieee8500.feeder.energised_phase_indices]
        return solved.substation_p_kW / 1000 + .1 * voltage.mean()

    scales = jnp.asarray([.9, 1.1], dtype=jnp.float32)
    gradients = jax.jit(jax.vmap(jax.grad(objective)))(scales)
    differences = jax.vmap(lambda scale: (objective(scale + .001) - objective(scale - .001)) / .002)(scales)
    assert np.isfinite(gradients).all()
    np.testing.assert_allclose(gradients, differences, rtol=3e-3, atol=1e-4)
    with jax.disable_jit():
        eager = ieee8500.solve_pf()
    assert bool(eager.status.converged)
    np.testing.assert_allclose(eager.measurements.bus_voltage_pu,
                               ieee8500.solve_pf().measurements.bus_voltage_pu, atol=2e-5)


def test_ieee8500_plot_retains_bus_geometry(ieee8500):
    axis = plot_network(ieee8500, meter_types=['battery', 'heat_pump', 'gen'] * 3)
    bus_markers = axis.collections[-2]
    np.testing.assert_allclose(bus_markers.get_offsets(), ieee8500.feeder.pf_model.bus_positions,
                               rtol=1e-6, atol=1e-7)
    assert len(bus_markers.get_offsets()) == 4876
    assert ieee8500.feeder.phase_bus_indices.shape == (8538,)
    plt.close(axis.figure)
