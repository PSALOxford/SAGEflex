"""Protect the historical single-feeder fleet declared by the public factory."""

from importlib.resources import files

import numpy as np

from benchmarks.case_study_4.single_device import single_device_config


def test_single_feeder_configuration_has_one_device_and_archived_placement(tmp_path):
    settings = single_device_config(runs_directory=tmp_path, solver='sparsax_klu')
    config = settings['algorithm'].config_class(**settings)
    devices = [agent['devices'][0] for agent in config.agent_configs]

    assert config.num_agents == 8500
    assert all(len(agent['devices']) == 1 for agent in config.agent_configs)
    assert [device['type'] for device in devices] == (
        ['battery'] * 2834 + ['heat_pump'] * 2833 + ['gen'] * 2833)
    assert config.environment_options['environment_parameters'].capacity_scale == (
        .012 * 100000 / 8500)
    assert config.environment_options['environment_parameters'].v_min == .9
    assert config.environment_options['environment_parameters'].v_max == 1.1

    resource = files('sageflex.data').joinpath('networks/ieee8500/network.npz')
    with np.load(str(resource)) as network:
        expected = np.random.RandomState(42).choice(
            network['placement'], 8500, replace=True)
    np.testing.assert_array_equal(
        [device['net_index'] for device in devices], expected)
    np.testing.assert_array_equal(expected[:10],
        [7044, 7478, 7314, 7279, 7822, 8353, 6650, 7422, 6514, 7666])
