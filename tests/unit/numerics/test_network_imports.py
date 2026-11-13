"""Public import contracts for physical feeder and transmission networks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.networks import DistributionNetwork, TransmissionNetwork


@pytest.mark.parametrize("name", ("n1_1", "13BusOxEmf", "4Bus-YY-Bal-xfmr"))
def test_bundled_csv_feeders_solve_on_their_nominal_voltage_bases(name):
    assert name in DistributionNetwork.available_networks()
    network = DistributionNetwork.create(network_name=name)
    solved = jax.jit(network.solve_pf)()
    assert bool(solved.status.converged)
    assert np.all(np.isfinite(solved.measurements.bus_voltage_pu))
    if name == "4Bus-YY-Bal-xfmr":
        np.testing.assert_allclose(network.feeder.bus_voltage_base_V[-3:], 4160 / np.sqrt(3))
        assert np.min(solved.measurements.bus_voltage_pu[-3:]) > 0.7


def test_pandapower_import_preserves_fused_buses_and_branch_extensions():
    pp = pytest.importorskip("pandapower")
    source = pp.create_empty_network(sn_mva=100)
    for index in (2, 10, 35, 80):
        pp.create_bus(source, vn_kv=110, index=index, in_service=index != 80)
    pp.create_ext_grid(source, bus=2, vm_pu=1.03, va_degree=4)
    pp.create_line_from_parameters(source, 2, 10, length_km=10,
        r_ohm_per_km=0.1, x_ohm_per_km=0.4, c_nf_per_km=10,
        g_us_per_km=0.5, max_i_ka=1)
    pp.create_impedance(source, 2, 10, rft_pu=0.01, xft_pu=0.1,
        rtf_pu=0.02, xtf_pu=0.15, sn_mva=100)
    pp.create_switch(source, bus=10, element=35, et="b", closed=True)
    pp.create_load(source, 35, p_mw=20, q_mvar=5)
    network = TransmissionNetwork.from_pandapower(source)
    np.testing.assert_array_equal(network.source_bus_ids, [2, 10, 35, 80])
    np.testing.assert_array_equal(network.source_bus_rows, [0, 1, 1, -1])
    solved = jax.jit(network.solve_pf)()
    pp.runpp(source, calculate_voltage_angles=True, init="flat",
        enforce_q_lims=False, voltage_depend_loads=False, lightsim2grid=False)
    assert bool(solved.status.converged)
    np.testing.assert_allclose(np.asarray(solved.measurements.bus_voltage_pu)[[0, 1]],
        source.res_bus.loc[[2, 35], "vm_pu"], atol=3e-6)
    np.testing.assert_allclose(solved.measurements.bus_angle_rad[0], np.deg2rad(4), atol=1e-7)
    def slack(scale):
        p, q = network.specified_power(jnp.full(network.fixed_demand_indices.shape, scale))
        return network.solve_pf(p, q).substation_p_kW
    gradient = jax.jit(jax.grad(slack))(jnp.float64(1))
    difference = (slack(1.001) - slack(0.999)) / 0.002
    np.testing.assert_allclose(gradient, difference, rtol=3e-3)


def test_ppc_import_keeps_offline_components_out_of_physics():
    case = {
        "baseMVA": 100,
        "bus": np.array([
            [10, 3, 0, 0, 0, 0, 1, 1.02, 0, 110, 1, 1.1, 0.9],
            [50, 2, 10, 3, 0, 0, 1, 1, 0, 110, 1, 1.1, 0.9],
        ], dtype=float),
        "gen": np.array([
            [10, 0, 0, 100, -100, 1.02, 100, 1, 100, 0],
            [50, 30, 10, 100, -100, 1.08, 100, 0, 100, 0],
        ], dtype=float),
        "branch": np.array([
            [10, 50, 0.01, 0.1, 0, 100, 100, 100, 0, 0, 1, -360, 360],
            [10, 50, 0, 0, 0, 100, 100, 100, 0, 0, 0, -360, 360],
        ], dtype=float),
    }
    network = TransmissionNetwork.from_ppc(case)
    solved = jax.jit(network.solve_pf)()
    assert bool(solved.status.converged)
    np.testing.assert_array_equal(network.bus_ids, [10, 50])
    np.testing.assert_array_equal(network.pq_idx, [1])
    assert float(solved.measurements.bus_voltage_pu[1]) < 1.02
    assert float(solved.measurements.line_flow_MVA[1]) == 0
