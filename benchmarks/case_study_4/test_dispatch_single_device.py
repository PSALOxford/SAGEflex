"""Check single-device dispatch against a real repeated-feeder CPU episode."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.data.assignments import gather_profile_values

from benchmarks.case_study_4.dispatch import (
    DEVICE_TYPES, block_mean_heatmap, compile_dispatch_rollout,
)
from benchmarks.case_study_4.fixed_actions import FixedPolicy
from sageflex.algorithms.api import PolicyEpisodeContext
from benchmarks.case_study_4.repeated_profiles import build_repeated_runtime
from benchmarks.case_study_4.test_repeated_profiles import single_feeder_profiles


def test_single_device_dispatch_keeps_passives_and_physical_row_order(
        single_feeder_profiles, record_property):
    _, config, base_provider = single_feeder_profiles
    with build_repeated_runtime(config, base_provider) as runtime:
        env = runtime.environment
        episode = runtime.episode_provider.get_episode(split='train', index=1)
        assert env.num_agents == env.num_devices == 6
        assert episode.metadata.source_block_id == 1
        base_key = jax.random.PRNGKey(config.evaluation_seed)
        physics_key, reset_key = jax.random.split(jax.random.fold_in(base_key, 0))
        action_key = jax.random.fold_in(base_key, 1)
        nominal = env.initial_state_arrays(use_random_perturbation=False)
        state, time_step = env.reset_env(reset_key, episode.step(0), nominal)
        actions = jnp.zeros(env.num_agents, dtype=jnp.float32)
        rollout, representatives = compile_dispatch_rollout(
            env, passive_meter_profiles=True)
        recorded = jax.device_get(jax.block_until_ready(rollout(
            FixedPolicy(actions, runtime.environment_metadata), episode.profiles, state, time_step, action_key, physics_key,
            PolicyEpisodeContext(jnp.int32(1), jnp.int32(episode.metadata.source_block_id)))))
        assert recorded['active'].shape == (96,)
        assert recorded['active'].all() and recorded['network_converged'].all()
        assert np.isfinite(recorded['network_residual']).all()

        # A direct first transition exposes the actual control and meter inputs.
        _, step_key = jax.random.split(physics_key)
        transition = env.step_env(step_key, state, actions, episode.step(1))
        context = transition.telemetry_context
        applied = context.device_output.buffers.net_load_contributions
        passive = state.profile_values['demand']['demand'] - state.profile_values['solar']['solar']
        expected_p = applied + passive
        np.testing.assert_array_equal(context.agent_metrics.net_load, expected_p)
        expected_q = .2 * expected_p
        direct = env.network.solve_pf(expected_p, expected_q,
            solver_state=state.network_state,
            fixed_demand_scale=state.profile_values['distribution_demand']['demand'])
        np.testing.assert_array_equal(context.power_flow_output.substation_p_kW, direct.substation_p_kW)
        np.testing.assert_array_equal(context.power_flow_output.substation_q_kVAr, direct.substation_q_kVAr)

        # Source values at transition t, including its fixed solar realization,
        # define the fleet trace; the next-state sentinel does not shift it.
        time_major = jax.tree.map(lambda values: jnp.moveaxis(values, -1, 0), episode.profiles)
        gathered = jax.jit(jax.vmap(lambda raw: gather_profile_values(
            raw, runtime.episode_provider.profile_plan)))(time_major)
        ticks = gathered['profile_clock']['source_global_step'][:, 0].astype(jnp.int32)
        multipliers = jax.vmap(lambda tick: jax.random.uniform(
            jax.random.fold_in(jax.random.PRNGKey(345), tick), (3,),
            dtype=jnp.float64, minval=.7, maxval=1.3))(ticks)
        solar = (gathered['solar']['solar'] * jnp.tile(multipliers, (1, 2))).astype(jnp.float32)
        expected_demand = np.asarray(gathered['demand']['demand']).sum(axis=1, dtype=np.float64)
        expected_solar = -np.asarray(solar).sum(axis=1, dtype=np.float64)
        fleet = recorded['fleet_net_power_kW']
        np.testing.assert_array_equal(fleet['demand'], expected_demand)
        np.testing.assert_array_equal(fleet['solar'], expected_solar)
        assert (fleet['demand'] > 0).all() and (fleet['solar'] < 0).all()
        assert (fleet['heat_pump'] >= 0).all() and (fleet['gen'] <= 0).all()
        fleet_total = sum(fleet.values())
        record_property('first_meter_power_sum_kW', float(jnp.sum(expected_p, dtype=jnp.float64)))
        np.testing.assert_allclose(fleet_total[0], jnp.sum(expected_p, dtype=jnp.float64), rtol=0, atol=3e-8)

        types = np.asarray([env.device_types_list[index] for index in env.controllable_indices_list])
        np.testing.assert_array_equal(types, ['battery', 'heat_pump', 'gen'] * 2)
        display_order = np.concatenate([np.flatnonzero(types == name) for name in DEVICE_TYPES])
        np.testing.assert_array_equal(display_order, [0, 3, 1, 4, 2, 5])
        counts = [len(env.device_indices_by_type[name]) for name in DEVICE_TYPES]
        assert counts == [2, 2, 2]
        power_fraction = recorded['control_net_power_fraction']
        assert power_fraction.shape == (96, 6)
        raw_copy = power_fraction.copy()
        heatmap, bin_counts = block_mean_heatmap(power_fraction[:, display_order], counts)
        np.testing.assert_array_equal(heatmap, power_fraction[:, display_order].T)
        np.testing.assert_array_equal(power_fraction, raw_copy)
        np.testing.assert_array_equal(bin_counts, np.ones(6))
        for name in DEVICE_TYPES:
            assert all(env.device_types_list[index] == name for index in representatives[name])
        record_property('maximum_network_residual', float(recorded['network_residual'].max()))
