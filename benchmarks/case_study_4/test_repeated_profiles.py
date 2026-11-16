"""Compare repeated source assignments and a full two-feeder CPU solve."""

from dataclasses import replace
from importlib.resources import files
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from sageflex.api import build_environment
from sageflex.data.assignments import build_profile_requirements, gather_profile_values
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.networks.profiles import build_network_profile_requirements

from benchmarks.case_study_4.repeated_profiles import (
    RepeatedFeederProfiles, build_repeated_runtime,
)
from benchmarks.case_study_4.single_device import single_device_config


@pytest.fixture
def single_feeder_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))

    def configuration(feeders):
        settings = single_device_config(agents_per_feeder=3, feeders=feeders,
            runs_directory=tmp_path / 'runs', solver='sparsax_klu')
        # Small test ratings keep this numerical check near the nominal feeder.
        # The formal 8500-agent capacity-scale regression is a separate test.
        ratio = .012 / settings['environment_options']['environment_parameters'].capacity_scale
        for agent in settings['agent_configs']:
            for name in ('passive_demand_peak_kW', 'passive_solar_peak_kW'):
                agent['devices'][0][name] *= ratio
        settings['environment_options']['environment_parameters'] = replace(
            settings['environment_options']['environment_parameters'], capacity_scale=.012)
        settings['test_fraction'] = .25
        return settings['algorithm'].config_class(**settings)

    base_config, full_config = configuration(1), configuration(2)
    environment = base_config.environment
    requirements = (
        *build_profile_requirements(base_config.agent_configs, environment.device_specs,
                                    environment.agent_spec),
        *build_network_profile_requirements(base_config, environment),
    )
    source = tmp_path / 'profiles'
    source.mkdir()
    groups = {}
    tick = np.arange(384)
    for requirement in requirements:
        name = requirement.schema.group
        columns = {signal.name: signal.name + '__' + signal.unit
                   for signal in requirement.schema.signals}
        frames = []
        for row in range(4 if name == 'demand' else 1):
            frame = dict(time_idx=tick, source_id=[f'source_{row}'] * len(tick))
            values = dict(import_price=.2 + tick / 10000., export_price=.1 + tick / 20000.,
                demand=np.where(tick < 288, .02 + .01 * row + .005 * np.sin(tick), .8),
                solar=np.where(tick < 288, .2 + .01 * np.cos(tick), .02),
                outdoor_temp=np.where(tick < 288, 17. + np.sin(tick / 96.), 40.),
                source_global_step=tick)
            for signal, column in columns.items():
                frame[column] = np.ones(len(tick)) if name == 'distribution_demand' else values[signal]
            frames.append(pd.DataFrame(frame))
        pd.concat(frames).to_csv(source / (name + '.csv'), index=False)
        groups[name] = dict(file=name + '.csv', id_column='source_id', signals=columns)
    (source / 'manifest.json').write_text(json.dumps(dict(schema_version='0.3.0',
        dataset_id='cs4-repeated-feeder-test', groups=groups,
        time_axis=dict(column='time_idx', step=1, interval_seconds=900,
                       independent_segment_seconds=86400))))
    (source / 'data-plan.json').write_text(json.dumps(dict(schema_version='provider-test-fixture')))
    provider = GrainEpisodeProvider(agent_configs=base_config.agent_configs,
        profile_requirements=requirements,
        profile_assignments=base_config.profile_assignments | {'path': str(source)},
        episode_length=96, num_parallel_envs=2, test_fraction=.25,
        validation_fraction=0., seed=4242, allowed_splits=('train', 'test'))
    yield base_config, full_config, provider
    provider.close()


def test_repeated_profiles_keep_compact_sources_statistics_and_schedule(single_feeder_profiles, tmp_path):
    _, full_config, base = single_feeder_profiles
    repeated = RepeatedFeederProfiles(full_config, base)
    assert repeated.num_agents == repeated.num_devices == 6
    demand = repeated.profile_plan.group('demand')
    assert demand.assignment_mode == 'repeat_single_feeder'
    np.testing.assert_array_equal(demand.source_rows, np.tile(base.profile_plan.group('demand').source_rows, 2))
    for name, values in base.get_normalization_stats('train').items():
        np.testing.assert_array_equal(repeated.get_normalization_stats('train')[name], np.tile(values, 2))
    np.testing.assert_array_equal(repeated.passive_net_max_abs_by_agent,
                                  np.tile(base.passive_net_max_abs_by_agent, 2))
    np.testing.assert_array_equal(repeated.tariff_max_abs_by_agent,
                                  np.tile(base.tariff_max_abs_by_agent, 2))
    assert repeated.get_split_episode_ids('train') == base.get_split_episode_ids('train') == (0, 1, 2)
    assert repeated.get_split_episode_ids('test') == (3,)
    episode = repeated.get_episode(split='train', index=0)
    np.testing.assert_array_equal(episode.profiles['demand']['demand'],
                                  base.get_episode(split='train', index=0).profiles['demand']['demand'])
    assert episode.profiles['demand']['demand'].shape == (4, 96)
    for index in range(96):
        raw = episode.step(index)
        base_values = gather_profile_values(raw, base.profile_plan)
        full_values = gather_profile_values(raw, repeated.profile_plan)
        for name in ('agent', 'heat_pump', 'demand', 'solar'):
            for signal in base_values[name]:
                np.testing.assert_array_equal(full_values[name][signal], np.tile(base_values[name][signal], 2))
    held_out = gather_profile_values(repeated.get_episode(split='test', index=0).step(0), repeated.profile_plan)
    assert np.all(held_out['demand']['demand'] - held_out['solar']['solar']
                  > repeated.get_normalization_stats('train')['net_demand_max'])

    expected = base.batches(split='train', batch_size=2, seed=4242, shuffle=True, repeat=True)
    actual = repeated.batches(split='train', batch_size=2, seed=4242, shuffle=True, repeat=True)
    try:
        for _ in range(4):
            left, right = next(expected), next(actual)
            assert left.metadata == right.metadata
            for first, second in zip(jax.tree.leaves(left.profiles), jax.tree.leaves(right.profiles), strict=True):
                np.testing.assert_array_equal(first, second)
        snapshot = actual.snapshot()
        next_expected = next(expected)
    finally:
        expected.close()
        actual.close()
    restored = repeated.restore_batches(snapshot)
    try:
        following = next(restored)
        assert following.metadata == next_expected.metadata
        for first, second in zip(jax.tree.leaves(following.profiles), jax.tree.leaves(next_expected.profiles), strict=True):
            np.testing.assert_array_equal(first, second)
    finally:
        restored.close()
    document = repeated.write_metadata(tmp_path / 'mapping')
    mapping = tmp_path / 'mapping' / document['mapping_file']
    assert hashlib.sha256(mapping.read_bytes()).hexdigest() == document['mapping_sha256']
    with np.load(mapping) as arrays:
        index = [group.group for group in repeated.profile_plan.groups].index('demand')
        np.testing.assert_array_equal(arrays[f'effective_{index}_source_rows'], demand.source_rows)


def test_repeated_profiles_produce_the_same_per_feeder_cpu_physics(single_feeder_profiles, record_property):
    base_config, full_config, base = single_feeder_profiles
    single = build_environment(base_config, data_split='test', episode_provider=base)
    with build_repeated_runtime(full_config, base) as runtime:
        repeated = runtime.environment
        episode = base.get_episode(split='train', index=0)
        transitions = []
        for environment in (single, repeated):
            nominal = environment.initial_state_arrays(use_random_perturbation=False)
            state, timestep = environment.reset_env(jax.random.PRNGKey(7), episode.step(0), nominal)
            assert timestep.observations.shape == (environment.num_agents * 8,)
            transitions.append(environment.step_env(jax.random.PRNGKey(8), state,
                jnp.zeros(environment.num_agents, dtype=jnp.float32), episode.step(1)))
        first, second = jax.device_get(transitions)
        np.testing.assert_array_equal(second.costs.raw_agent, np.tile(first.costs.raw_agent, 2))
        np.testing.assert_array_equal(second.telemetry_context.agent_metrics.net_load,
            np.tile(first.telemetry_context.agent_metrics.net_load, 2))
        for field in ('stored_energy_kWh', 'indoor_temperature_degC', 'previous_generator_power_kW'):
            np.testing.assert_array_equal(getattr(second.next_state, field), np.tile(getattr(first.next_state, field), 2))
        for name in ('agent', 'heat_pump', 'demand', 'solar'):
            for signal in first.next_state.profile_values[name]:
                np.testing.assert_array_equal(second.next_state.profile_values[name][signal],
                    np.tile(first.next_state.profile_values[name][signal], 2))
        left = first.telemetry_context.power_flow_output
        right = second.telemetry_context.power_flow_output
        assert left.status.converged and right.status.converged
        resource = files('sageflex.data').joinpath('networks/ieee8500/network.npz')
        with np.load(str(resource)) as network:
            high_voltage = np.flatnonzero(np.char.startswith(network['node_names'][3:], 'HVMV_SUB_HSB.'))
        private = np.setdiff1d(np.arange(len(left.measurements.bus_voltage_pu)), high_voltage)
        # Public voltage measurements are float32. Use the existing IEEE8500
        # multi-feeder regression's 2e-6 pu criterion, rather than bitwise identity.
        np.testing.assert_allclose(right.measurements.bus_voltage_pu[:3],
            left.measurements.bus_voltage_pu[high_voltage], rtol=0., atol=2e-6)
        for feeder in range(2):
            start = 3 + feeder * len(private)
            actual = right.measurements.bus_voltage_pu[start:start + len(private)]
            expected = left.measurements.bus_voltage_pu[private]
            record_property(f'feeder_{feeder}_voltage_max_abs_difference',
                            float(np.max(np.abs(actual - expected))))
            np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-6)
