"""Retain archived float64 solar draws and typed public state through JIT."""

from dataclasses import replace
import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.data.assignments import build_profile_requirements, gather_profile_values
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.networks.profiles import build_network_profile_requirements

from benchmarks.case_study_4.gradmap_configuration import gradmap_config


def test_source_clock_retains_legacy_draws_and_float32_state(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path/'cache'))
    settings = gradmap_config(data_path='fixture', runs_directory=tmp_path/'runs',
        agents=3, feeders=1, batch=1, network_name='ieee13', solver='sparsax_klu')
    config = settings['algorithm'].config_class(**settings)
    config = replace(config, hours=1., steps_per_environment_per_update=4, test_fraction=.25)
    environment_class = config.environment
    requirements = (*build_profile_requirements(config.agent_configs,
        environment_class.device_specs, environment_class.agent_spec),
        *build_network_profile_requirements(config, environment_class))
    source = tmp_path/'profiles'
    source.mkdir()
    groups = {}
    constants = dict(import_price=.2, export_price=.1, demand=.1, solar=.3,
                     outdoor_temp=17.)
    for requirement in requirements:
        group = requirement.schema.group
        columns = {signal.name: signal.name+'__'+signal.unit
                   for signal in requirement.schema.signals}
        frame = dict(time_idx=np.arange(16), source_id=['source']*16)
        for signal, column in columns.items():
            frame[column] = np.arange(16) if signal == 'source_global_step' else np.full(
                16, 1. if group == 'distribution_demand' else constants[signal])
        pd.DataFrame(frame).to_csv(source/(group+'.csv'), index=False)
        groups[group] = dict(file=group+'.csv', id_column='source_id', signals=columns)
    (source/'manifest.json').write_text(json.dumps(dict(schema_version='0.3.0',
        dataset_id='cs4-source-clock-fixture', groups=groups,
        time_axis=dict(column='time_idx', step=1, interval_seconds=900,
                       independent_segment_seconds=3600))))
    (source/'data-plan.json').write_text(json.dumps(dict(schema_version='provider-test-fixture')))
    provider = GrainEpisodeProvider(agent_configs=config.agent_configs,
        profile_requirements=requirements,
        profile_assignments=config.profile_assignments | {'path': str(source)},
        episode_length=4, num_parallel_envs=1, test_fraction=.25, validation_fraction=0.)
    try:
        env = environment_class(agent_configs=config.agent_configs, hours=1., dt=.25,
            network_name=config.network_name, episode_provider=provider,
            **config.environment_options)
        episode = provider.get_episode_profiles(0, split='train')
        initial_step = slice_episode_step(episode, 0)
        initial = env.initial_state_arrays(use_random_perturbation=False)
        state, _ = env.reset_from_state(jax.random.PRNGKey(1), initial_step, initial)
        next_step = slice_episode_step(episode, 1)
        actions = jnp.zeros((3,), dtype=jnp.float32)
        eager, _, _ = env.step_arrays(jax.random.PRNGKey(2), state, actions, next_step)
        compiled, _, _ = jax.jit(env.step_arrays)(jax.random.PRNGKey(2), state, actions, next_step)
        public_transition = env.step_arrays(jax.random.PRNGKey(2), state, actions, next_step)
        diagnostic_state, diagnostic_step, diagnostic_telemetry = env.step_arrays_with_telemetry(
            jax.random.PRNGKey(2), state, actions, next_step)
        for expected, observed in zip(jax.tree.leaves(public_transition),
            jax.tree.leaves((diagnostic_state, diagnostic_step, diagnostic_telemetry['network_solver_converged'])), strict=True):
            np.testing.assert_array_equal(np.asarray(observed), np.asarray(expected))
        _, _, telemetry = env.step_with_telemetry(jax.random.PRNGKey(2), state,
            {name: jnp.zeros((1,), dtype=jnp.float32) for name in env.agents}, next_step)
        np.testing.assert_array_equal(diagnostic_telemetry['network_solver_residual'], telemetry['network_solver_residual'])
        for observed, profile_step, tick in ((state, initial_step, 0), (eager, next_step, 1),
                                              (compiled, next_step, 1)):
            base = gather_profile_values(profile_step, provider.profile_plan)['solar']['solar']
            multipliers = jax.random.uniform(jax.random.fold_in(jax.random.PRNGKey(345), tick),
                (3,), dtype=jnp.float64, minval=.7, maxval=1.3)
            expected = (base*multipliers[env.solar_owner_indices]).astype(jnp.float32)
            np.testing.assert_array_equal(observed.profile_values['solar']['solar'], expected)
            assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(observed.profile_values))
    finally:
        provider.close()
