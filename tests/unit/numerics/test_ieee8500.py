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


def test_one_copy_preserves_ieee8500(ieee8500):
    single = DistributionNetwork.create(
        network_name='ieee8500_multi_1', num_meters=9, seed=42,
        feeder_base_load_scale=.2, distribution_power_flow='implicit_zbus',
        distribution_linear_solver=ieee8500.distribution_linear_solver,
    )
    for name in ('node_names', 'bus_names', 'placement', 'line_bus_pairs'):
        np.testing.assert_array_equal(single.feeder.pf_model.case[name], ieee8500.feeder.pf_model.case[name])
    for actual, expected in zip(jax.tree.leaves(single.solve_pf()),
                                jax.tree.leaves(ieee8500.solve_pf()), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=5e-7)


@pytest.fixture(scope='module')
def three_feeders(ieee8500):
    return DistributionNetwork.create(
        network_name='ieee8500_multi_3', num_meters=9, seed=42,
        feeder_base_load_scale=.2, distribution_power_flow='implicit_zbus',
        distribution_linear_solver=ieee8500.distribution_linear_solver,
    )


def test_multi_feeder_source_scaling_and_cross_gradients(ieee8500, three_feeders):
    network = three_feeders
    case = network.feeder.pf_model.case
    single = ieee8500.solve_pf()
    solved = network.solve_pf()
    assert bool(solved.status.converged)
    assert len(case['node_names']) == 6 + 3 * 8535
    assert len(case['bus_names']) == 2 + 3 * 4874
    assert len(case['branch_names']) == 1 + 3 * 3698
    assert np.sum(case['bus_names'] == 'sourcebus') == 1
    assert np.sum(case['bus_names'] == 'hvmv_sub_hsb') == 1
    original = ieee8500.feeder.pf_model.case
    original_rows = {name: row for row, name in enumerate(original['node_names'][3:])}
    private_rows = np.flatnonzero(np.char.startswith(case['node_names'].astype(str)[3:], 'feeder_1:'))
    comparison = [original_rows[case['node_names'][row + 3].split(':', 1)[1]] for row in private_rows]
    np.testing.assert_allclose(solved.measurements.bus_voltage_pu[private_rows],
                               single.measurements.bus_voltage_pu[np.asarray(comparison)], atol=2e-6)
    np.testing.assert_allclose(solved.substation_p_kW, 3 * single.substation_p_kW, rtol=1e-6)
    np.testing.assert_allclose(solved.measurements.line_current_A[0],
                               3 * single.measurements.line_current_A[np.flatnonzero(
                                   original['branch_names'] == 'Reactor.hvmv_sub_hsb')[0]], atol=1e-4)

    def other_feeder_voltage(scale):
        demand = jnp.ones(network.feeder.fixed_demand_indices.shape, dtype=jnp.float32)
        demand = demand.at[:2354].set(scale)
        return network.solve_pf(fixed_demand_scale=demand).measurements.bus_voltage_pu[private_rows].mean()

    scales = jnp.asarray([.9, 1.1], dtype=jnp.float32)
    gradients = jax.jit(jax.vmap(jax.grad(other_feeder_voltage)))(scales)
    differences = jax.vmap(lambda scale: (other_feeder_voltage(scale + .05)
                                          - other_feeder_voltage(scale - .05)) / .1)(scales)
    assert np.all(gradients < -1e-5)
    np.testing.assert_allclose(gradients, differences, rtol=1e-2, atol=1e-6)


def test_multi_feeder_profiles_environment_and_shared_plot(three_feeders, tmp_path):
    from types import SimpleNamespace

    from sageflex.envs.distnet_env import DistNetEnv, EnvironmentParameters
    from sageflex.evaluation.rollouts import collect_rollout
    from sageflex.viz_tools import animate_rollout
    from sageflex.viz_tools.grid import build_grid_layout
    from envs.test_env_base import _battery_cfg, _provider_for

    parameters = EnvironmentParameters(
        capacity_scale=1., distribution_power_flow='implicit_zbus',
        distribution_linear_solver=three_feeders.distribution_linear_solver,
    )
    requirement, = DistNetEnv.network_profile_requirements(SimpleNamespace(
        network_name='ieee8500_multi_3', environment_options={'environment_parameters': parameters}))
    assert requirement == three_feeders.profile_requirements[0]
    assert len(requirement.targets) == 3 * 2354
    configs = [{'agent_name': f'home_{i}', 'devices': [_battery_cfg()]} for i in range(9)]
    provider = _provider_for(configs, episode_length=1, network_requirements=(requirement,))
    env = DistNetEnv(agent_configs=configs, hours=1, dt=1., network_name='ieee8500_multi_3',
                    environment_parameters=parameters, episode_provider=provider)
    np.testing.assert_array_equal(env.network.feeder.fixed_demand_indices, three_feeders.feeder.fixed_demand_indices)
    rollout = collect_rollout(env, lambda timestep, state, key: (
        {agent: jnp.zeros(1, dtype=jnp.float32) for agent in env.agents}, key),
        jax.random.key(0), include_grid_telemetry=True)
    assert rollout.num_steps == 1
    assert np.all(rollout.telemetry['network_solver_converged'])
    axis = plot_network(env.network)
    positions = build_grid_layout(env).bus_positions
    np.testing.assert_allclose(axis.collections[-2].get_offsets(), positions, atol=1e-6)
    plt.close(axis.figure)
    animation = animate_rollout(env, rollout, save_path=tmp_path / 'multi.gif', dpi=40, show=False)
    plt.close(animation._fig)
