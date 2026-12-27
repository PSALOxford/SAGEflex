"""Check independent fleet draws, training extrema and two-feeder physics."""

from contextlib import closing
from dataclasses import replace
import json
from functools import partial
import pandas as pd
import pytest
from sageflex.api import build_environment
from sageflex.data.assignments import build_profile_requirements
from sageflex.networks.profiles import build_network_profile_requirements
from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.data.providers import GrainEpisodeProvider
from demonstration_projects.case_study_4.conf.config import (
    CURVE_GRIDS, IndependentFeederProfiles,
    fleet_sample_arrays, fleet_sampling_manifest, experiment,
)


def test_independent_samples_preserve_marginals_mapping_and_seed():
    settings = dict(agents_per_feeder=9, fleet_seed=42, solver='sparsax_klu')
    full = experiment(feeders=120, **settings)
    samples = fleet_sample_arrays(full['agent_configs'])
    repeated = fleet_sample_arrays(experiment(feeders=120, **settings)['agent_configs'])
    first = fleet_sample_arrays(experiment(feeders=1, **settings)['agent_configs'])
    for name in ('raw_capacity_or_power', 'battery_curves', 'local_net_index'):
        np.testing.assert_array_equal(samples[name], repeated[name])
        np.testing.assert_array_equal(samples[name][:1], first[name])
    assert set(fleet_sampling_manifest(samples, 42)['unique_feeders'].values()) == {120}
    ratings = samples['raw_capacity_or_power']
    for selected, nominal in ((slice(0, 3), 10.), (slice(3, 6), 5.6), (slice(6, 9), 5.)):
        assert np.all((ratings[:, selected] >= .7 * nominal) & (ratings[:, selected] <= 1.3 * nominal))
    for index, grid in enumerate(CURVE_GRIDS.values()):
        assert np.isin(samples['battery_curves'][:, :, index], grid).all()
    with np.load(str(files('sageflex.networks').joinpath('cases/ieee8500/network.npz'))) as archive:
        names = archive['node_names']
        private = np.setdiff1d(np.arange(len(names)),
            np.r_[0:3, np.flatnonzero(np.char.startswith(names, 'HVMV_SUB_HSB.'))])
        assert np.isin(samples['local_net_index'], archive['placement']).all()
    global_positions = np.asarray([agent['devices'][0]['net_index']
        for agent in full['agent_configs']]).reshape(120, 9)
    local_positions = global_positions - 3 - np.arange(120)[:, None] * len(private)
    np.testing.assert_array_equal(private[local_positions], samples['local_net_index'] + 3)
    # Passive ratings use the baseline scale before the additional control multiplier.
    scale = .012 * 100000 / 9
    for index, agent in enumerate(full['agent_configs'][:9]):
        control = agent['devices'][0]
        power = ratings[0, index] * (.5 if index < 3 else 1.)
        scaled = float(np.float32(np.float32(power) * np.float32(scale)))
        assert control['passive_demand_peak_kW'] == 32. * scaled
        assert control['passive_solar_peak_kW'] == 2. * scaled * (.5 if index % 3 % 2 == 0 else 1.5)


def small_config(tmp_path):
    settings = experiment(feeders=2, agents_per_feeder=3,
        fleet_seed=42, runs_directory=tmp_path / 'runs', solver='sparsax_klu')
    original = settings['environment_options']['environment_parameters']
    ratio = .012 / original.capacity_scale
    for agent in settings['agent_configs']:
        for name in ('passive_demand_peak_kW', 'passive_solar_peak_kW'):
            agent['devices'][0][name] *= ratio
    settings['environment_options']['environment_parameters'] = replace(original, capacity_scale=.012)
    return settings['algorithm'].config_class(**settings)


def test_independent_training_extrema_match_explicit_float32_sum(single_feeder_profiles, tmp_path):
    _, _, base = single_feeder_profiles
    provider = IndependentFeederProfiles(small_config(tmp_path), base)

    def explicit_net_demand(profiles):
        net_demand = np.zeros((6, 96), dtype=np.float32)
        for group in provider.profile_plan.groups:
            signal = group.requirement.net_demand_signal
            if signal is None:
                continue
            for owner, row, scale in zip(group.owner_indices, group.source_rows, group.scales, strict=True):
                net_demand[owner] += profiles[group.group][signal][row] * scale * group.requirement.net_demand_sign
        return net_demand

    expanded = {split: np.concatenate([
        explicit_net_demand(base.get_episode_profiles(index, split))
        for index in range(base.get_split_episode_count(split))], axis=1)
        for split in ('train', 'validation')}
    stats = provider.get_normalization_stats('train')
    np.testing.assert_array_equal(stats['net_demand_min'], expanded['train'].min(axis=1))
    np.testing.assert_array_equal(stats['net_demand_max'], expanded['train'].max(axis=1))
    assert np.all(expanded['validation'].max(axis=1) > stats['net_demand_max'])
    np.testing.assert_array_equal(provider.passive_net_max_abs_by_agent,
        np.abs(np.concatenate(tuple(expanded.values()), axis=1)).max(axis=1))
    assert not np.array_equal(stats['net_demand_max'], np.tile(base.get_normalization_stats('train')['net_demand_max'], 2))
    for name, values in base.get_normalization_stats('train').items():
        if name not in ('net_demand_min', 'net_demand_max'):
            np.testing.assert_array_equal(stats[name], np.tile(values, 2))
    np.testing.assert_array_equal(provider.profile_plan.group('demand').source_rows,
        np.tile(base.profile_plan.group('demand').source_rows, 2))
    np.testing.assert_array_equal(provider.profile_plan.group("solar").source_rows,
                                  [0, 1, 2, 0, 1, 2])
    assert provider.get_split_episode_ids('train') == (0, 1, 2)
    assert provider.get_split_episode_ids('validation') == (3,)
    expected = base.batches(split='train', batch_size=2, seed=4242, shuffle=True, repeat=True)
    actual = provider.batches(split='train', batch_size=2, seed=4242, shuffle=True, repeat=True)
    try:
        for _ in range(4):
            assert next(expected).metadata == next(actual).metadata
    finally:
        expected.close()
        actual.close()


def test_training_reader_with_no_validation_keeps_finite_bounds(single_feeder_profiles, tmp_path):
    config, _, base = single_feeder_profiles
    with GrainEpisodeProvider(
        agent_configs=config.agent_configs,
        profile_requirements=tuple(group.requirement for group in base.profile_plan.groups),
        profile_assignments=config.profile_assignments | {'path': str(base.dataset_root)},
        episode_length=96, num_parallel_envs=2,
        validation_fraction=0., seed=4242, allowed_splits=('train', 'validation'),
    ) as training_reader:
        provider = IndependentFeederProfiles(small_config(tmp_path), training_reader)
        assert provider.get_split_episode_count('validation') == 0
        stats = provider.get_normalization_stats('train')
        assert np.isfinite(provider.passive_net_max_abs_by_agent).all()
        np.testing.assert_array_equal(provider.passive_net_max_abs_by_agent,
            np.maximum(np.abs(stats['net_demand_min']), np.abs(stats['net_demand_max'])))


def test_independent_two_feeder_forward_and_action_gradient(single_feeder_profiles, tmp_path):
    _, _, base = single_feeder_profiles
    with closing(IndependentFeederProfiles(small_config(tmp_path), base)) as provider:
        environment = build_environment(small_config(tmp_path), episode_provider=provider, data_split='train')
        episode = base.get_episode(split='train', index=0)
        nominal = environment.initial_state_arrays(use_random_perturbation=False)
        state, _ = environment.reset_env(jax.random.PRNGKey(7), episode.step(0), nominal)

        profile = episode.step(0)["solar"]["solar"]
        expected = np.tile(np.asarray(profile), 2) * provider.profile_plan.group("solar").scales
        np.testing.assert_array_equal(state.profile_values["solar"]["solar"], expected)

        def step(actions):
            transition = environment.step_env(jax.random.PRNGKey(8), state, actions, episode.step(1))
            return jnp.sum(transition.costs.raw_agent), transition

        (cost, transition), gradient = jax.jit(jax.value_and_grad(step, has_aux=True))(
            jnp.zeros(6, dtype=jnp.float32))
        assert environment.num_agents == environment.num_devices == 6
        assert transition.telemetry_context.power_flow_output.status.converged
        assert np.isfinite(np.asarray(cost)) and np.isfinite(np.asarray(gradient)).all()
        assert gradient.shape == (6,)
        assert np.any(np.asarray(gradient) != 0.)
        assert not np.array_equal(transition.next_state.profile_values['demand']['demand'][:3],
                                  transition.next_state.profile_values['demand']['demand'][3:])


@pytest.fixture
def single_feeder_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))

    def configuration(feeders):
        settings = experiment(agents_per_feeder=3, feeders=feeders,
            runs_directory=tmp_path / 'runs', solver='sparsax_klu')
        # Small test ratings keep this numerical check near the nominal feeder.
        # The formal 8500-agent capacity-scale regression is a separate test.
        ratio = .012 / settings['environment_options']['environment_parameters'].capacity_scale
        for agent in settings['agent_configs']:
            for name in ('passive_demand_peak_kW', 'passive_solar_peak_kW'):
                agent['devices'][0][name] *= ratio
        settings['environment_options']['environment_parameters'] = replace(
            settings['environment_options']['environment_parameters'], capacity_scale=.012)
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
        for row in range({'demand': 4, 'solar': 3}.get(name, 1)):
            frame = dict(time_idx=tick, source_id=[f'source_{row}'] * len(tick))
            values = dict(import_price=.2 + tick / 10000., export_price=.1 + tick / 20000.,
                demand=np.where(tick < 288, .02 + .01 * row + .005 * np.sin(tick), .8),
                solar=np.where(tick < 288, .2 + .04 * row + .01 * np.cos(tick), .02),
                outdoor_temp=np.where(tick < 288, 17. + np.sin(tick / 96.), 40.))
            for signal, column in columns.items():
                frame[column] = np.ones(len(tick)) if name == 'distribution_demand' else values[signal]
            frames.append(pd.DataFrame(frame))
        pd.concat(frames).to_csv(source / (name + '.csv'), index=False)
        groups[name] = dict(file=name + '.csv', id_column='source_id', signals=columns)
    (source / 'manifest.json').write_text(json.dumps(dict(schema_version='0.3.0',
        dataset_id='cs4-repeated-feeder-test', groups=groups,
        time_axis=dict(column='time_idx', step=1, interval_seconds=900,
                       independent_segment_seconds=86400))))
    provider = GrainEpisodeProvider(agent_configs=base_config.agent_configs,
        profile_requirements=requirements,
        profile_assignments=base_config.profile_assignments | {'path': str(source)},
        episode_length=96, num_parallel_envs=2,
        validation_fraction=0.25, seed=4242, allowed_splits=('train', 'validation'))
    yield base_config, full_config, provider
    provider.close()
