"""Physical equivalence and current-limit semantics of multiple PV feeders."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs.networks.feeder_config import DistributionFeeder
from sageflex.envs.networks.transmission_core import TransmissionNetworkCore
from sageflex.envs.networks.transmission_distribution import TransmissionDistributionNetwork
from sageflex.networks.transmission_nr_sparse import make_pv_connection_case


def test_exact_feeder_batches_preserve_independent_physics_and_meter_order():
    with pytest.raises(TypeError, match="integer bus ID"):
        TransmissionNetworkCore.create(connection_bus=(9.1, 9.9))
    # Interleaved membership and unequal counts exercise gather/scatter and the
    # exact-size groups, rather than accidentally relying on contiguous agents.
    names = ("a", "b", "c", "d", "e")
    feeders = (
        DistributionFeeder("north", ("e", "a"), 9, power_scale=2.),
        DistributionFeeder("east", ("c",), 10, power_scale=3.),
        DistributionFeeder("south", ("b", "d"), 14, power_scale=4.),
    )
    network = TransmissionDistributionNetwork.create(
        distribution_kwargs=dict(
            network_name="ieee13", num_meters=5, seed=42, v_min=.95, v_max=1.05,
            i_limit=300., episode_length=24, feeder_base_load_scale=.2,
            meter_to_bus=[None] * 5, distribution_derivative="implicit",
        ),
        distribution_feeders=feeders, agent_names=names,
        transmission_case="case14", transmission_connection_bus=10,
        transmission_max_iterations=20, transmission_power_scale=None,
        transmission_v_min=.94, transmission_v_max=1.06,
        transmission_line_mva_limit=None, transmission_tolerance=1e-5,
    )
    assert network.feeder_groups == ((0, 2), (1,))
    targets = network.profile_requirements[0].targets
    assert targets[0].network_target_name.startswith("north/")
    assert targets[-1].network_target_name.startswith("south/")
    p = jnp.asarray([10., 30., 70., 80., 120.], dtype=jnp.float32)
    q = p * .1
    profile = {
        "distribution_demand": {"demand": jnp.linspace(.2, .7, len(targets), dtype=jnp.float32)},
        "transmission_demand": {"demand": jnp.full(network.transmission.fixed_demand_indices.shape, .4, dtype=jnp.float32)},
    }
    state = network.initial_state()
    with pytest.raises(ValueError, match="shape"):
        network.step(state, p[:-1], q[:-1], profile)
    solved = jax.jit(network.step)(state, p, q, profile)
    assert bool(solved.status.converged)
    assert network.transmission.connection_bus == (9, 10, 14)
    for index, distribution in enumerate(network.distributions):
        agents = network.agent_indices[index]
        independent = jax.jit(distribution.step)(
            state.distribution[index], p[agents], q[agents],
            {"distribution_demand": {"demand": profile["distribution_demand"]["demand"][network.demand_indices[index]]}},
        )
        np.testing.assert_allclose(solved.measurements.feeder_p_kW[index], independent.substation_p_kW, rtol=2e-6)
        np.testing.assert_allclose(solved.measurements.distribution.meter_voltage_pu[agents], independent.measurements.meter_voltage_pu, rtol=2e-6)
    np.testing.assert_allclose(solved.substation_p_kW, solved.measurements.feeder_p_kW.sum())


def test_branch_end_currents_match_independent_newton_solution_and_rating_units():
    pytest.importorskip("pypower")
    from pypower.newtonpf import newtonpf
    from pypower.ppoption import ppoption

    core = TransmissionNetworkCore.create(
        case_name="case30", connection_bus=(7, 21, 30),
        distribution_power_scale=(20., 15., 10.), line_constraint="current",
    )
    imports = jnp.asarray([500., 800., 600.], dtype=jnp.float32)
    solved = jax.jit(core.step)(imports)
    assert float(solved.residual) < 1e-5
    case = make_pv_connection_case("case30", (7, 21, 30))
    specified_p = case.p_inj.copy()
    indices = np.asarray(core.connection_bus_index)
    specified_p[indices] += (case.bus[indices, 2] - np.asarray(imports) * np.asarray(core.distribution_power_scale) / 1000.) / case.base_mva
    voltage, converged, _ = newtonpf(
        case.ybus, specified_p + 1j * case.q_inj,
        case.v_mag_init * np.exp(1j * case.theta_init), case.slack_idx,
        case.pv_idx, case.pq_idx, ppoption(VERBOSE=0, PF_TOL=1e-10),
    )
    assert converged
    np.testing.assert_allclose(solved.bus_voltage_pu, np.abs(voltage), atol=3e-6)
    ends = np.stack((case.branch_from, case.branch_to), axis=1)
    currents_pu = np.stack((
        case.branch_yff * voltage[case.branch_from] + case.branch_yft * voltage[case.branch_to],
        case.branch_ytf * voltage[case.branch_from] + case.branch_ytt * voltage[case.branch_to],
    ), axis=1)
    base_A = case.base_mva * 1000. / (np.sqrt(3.) * case.bus[ends, 9])
    np.testing.assert_allclose(solved.line_current_A, np.abs(currents_pu) * base_A, rtol=2e-4, atol=2e-3)
    np.testing.assert_allclose(core.line_current_limits_A, case.branch[:, 5, None] / case.base_mva * base_A, rtol=1e-6)
    assert core.current_limit_source == "case_RATE_A_at_base_kV"
    # Charging/shunts make the branch ends distinct; don't silently keep only
    # the from end or use a single system-wide current limit.
    assert np.max(np.abs(np.asarray(solved.line_current_A)[:, 0] - np.asarray(solved.line_current_A)[:, 1])) > 1.
    assert np.unique(np.asarray(core.line_current_limits_A)).size > 1
