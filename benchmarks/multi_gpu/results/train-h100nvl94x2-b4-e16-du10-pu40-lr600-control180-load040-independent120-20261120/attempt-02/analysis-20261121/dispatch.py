"""Record actual dispatch and network limits from a frozen million-agent policy."""

from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithm_tools.artifacts import (
    environment_metadata_document, load_policy_artifact, write_json_document,
)
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.algorithms.api import PolicyEpisodeContext
from sageflex.evaluation.rollouts import scan_policy_episode
from sageflex.viz_tools.dispatch import block_mean_heatmap
from benchmarks.case_study_4.fixed_actions import FixedPolicy


DEVICE_TYPES = ('battery', 'heat_pump', 'gen')


def compile_dispatch_rollout(env, *, passive_meter_profiles=False):
    """Run all agents together and retain actual power, states and network signals."""
    controlled = jnp.asarray(env.controllable_indices, dtype=jnp.int32)
    ratings = env.max_power_list[controlled]
    recorded_types = DEVICE_TYPES if passive_meter_profiles else (*DEVICE_TYPES, 'demand', 'solar')
    indices = {name: jnp.asarray(env.device_indices_by_type[name], dtype=jnp.int32)
               for name in recorded_types}
    representatives = {name: positions[jnp.asarray([0, len(positions)//2, len(positions)-1])]
                       for name, positions in indices.items() if name in DEVICE_TYPES}
    battery_capacity = env.capacity_list[indices['battery']]
    feeder = env.network.feeder
    node_names = np.asarray(feeder.pf_model.case["node_names"], dtype=str)[3:]
    monitored = np.asarray(feeder.energised_phase_indices)
    high_voltage = np.flatnonzero(np.char.startswith(node_names, "HVMV_SUB_HSB."))
    displayed = monitored[~np.isin(monitored, high_voltage)]
    phase_ids = np.asarray(feeder.phase_ids)
    phase_rows = [jnp.asarray(displayed[phase_ids[displayed] == phase]) for phase in range(3)]

    def record_step(previous, candidate, candidate_step, actions, telemetry):
        voltage = telemetry["distribution_bus_voltage_pu"]
        battery_soc = candidate.stored_energy_kWh[indices['battery']] / battery_capacity
        temperature = candidate.indoor_temperature_degC[indices['heat_pump']]
        generator_fraction = (telemetry["device_action_power_kW"][indices['gen']]
                              / env.max_power_list[indices['gen']])
        raw_global = candidate_step.constraints.raw_global_violations
        agent_constraints = candidate_step.constraints
        fleet_power = {name: jnp.sum(
            telemetry["device_net_load_kW"][positions], dtype=jnp.float64)
            for name, positions in indices.items()}
        if passive_meter_profiles:
            fleet_power['demand'] = jnp.sum(previous.profile_values['demand']['demand'], dtype=jnp.float64)
            fleet_power['solar'] = -jnp.sum(previous.profile_values['solar']['solar'], dtype=jnp.float64)
        return dict(
            # Applied import-positive control-device power, excluding passives.
            control_net_power_fraction=(telemetry["device_net_load_kW"][controlled] / ratings),
            fleet_net_power_kW=fleet_power,
            substation_power_kW=candidate.substation_p_kW,
            phase_voltage_min=jnp.stack([jnp.min(voltage[rows]) for rows in phase_rows]),
            phase_voltage_max=jnp.stack([jnp.max(voltage[rows]) for rows in phase_rows]),
            original_phase_voltage_min=jnp.asarray([
                candidate.v_min_A, candidate.v_min_B, candidate.v_min_C]),
            original_phase_voltage_max=jnp.asarray([
                candidate.v_max_A, candidate.v_max_B, candidate.v_max_C]),
            network_raw_violation={name: raw_global[env.global_constraint_raw_names[name]]
                                   for name in env.global_constraint_names},
            network_normalized_violation=candidate_step.constraints.normalised_global_violations,
            network_applicability=candidate_step.constraints.global_applicability,
            network_converged=telemetry["network_solver_converged"], network_residual=telemetry["network_solver_residual"],
            network_iterations=telemetry["network_solver_iterations"],
            cost=(jnp.sum(candidate_step.costs.raw_agent)
                  + candidate_step.costs.raw_global_extra),
            import_price_mean=jnp.mean(previous.profile_values['agent']['import_price']),
            battery_soc_mean=(jnp.sum(candidate.stored_energy_kWh[indices['battery']],
                                     dtype=jnp.float64)
                              / jnp.sum(battery_capacity, dtype=jnp.float64)),
            battery_soc_min=jnp.min(battery_soc), battery_soc_max=jnp.max(battery_soc),
            battery_soc_representatives=(candidate.stored_energy_kWh[representatives['battery']]
                                        / env.capacity_list[representatives['battery']]),
            temperature_mean=jnp.mean(temperature), temperature_min=jnp.min(temperature),
            temperature_max=jnp.max(temperature),
            temperature_representatives=candidate.indoor_temperature_degC[representatives['heat_pump']],
            generator_fraction_mean=jnp.mean(generator_fraction),
            generator_fraction_min=jnp.min(generator_fraction),
            generator_fraction_max=jnp.max(generator_fraction),
            generator_fraction_representatives=(telemetry["device_action_power_kW"][representatives['gen']]
                                               / env.max_power_list[representatives['gen']]),
            requested_action_representatives={name: actions[env.device_to_agent[positions]]
                                             for name, positions in representatives.items()},
            raw_constraint_events={name: jnp.sum(
                agent_constraints.agent_applicability[name]
                & (agent_constraints.raw_agent_violations[env.agent_constraint_specs[
                    env.agent_constraint_names.index(name)].raw_name] > 1e-8), dtype=jnp.int64)
                for name in env.agent_constraint_names},
            terminated=candidate_step.terminated, truncated=candidate_step.truncated,
        )

    @jax.jit
    def rollout(policy, profiles, state, time_step, action_key, environment_key, context):
        policy_state = policy.prepare_episode(policy.initial_state(()), context)
        policy_state = policy.reset(policy_state, jnp.bool_(True))
        _, (valid, records) = scan_policy_episode(
            env, policy, state, time_step, policy_state, action_key, environment_key,
            profiles, deterministic=True, record_step=record_step, include_grid_telemetry=True,
        )
        return dict(active=valid, **records)

    return rollout, representatives




def evaluate_dispatch(runtime, config, policy_path, output, *, day_index=0,
                      split='test', passive_meter_profiles=False):
    """Replay a declared chronological day for the final policy and zero controls."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    env = runtime.environment
    provider = runtime.episode_provider
    episode = provider.get_episode(split=split, index=day_index)
    # This visual day is fixed in advance; it does not select or change weights.
    metadata = environment_metadata_document(runtime.environment_metadata)
    stored = load_policy_artifact(Path(policy_path), expected_algorithm=config.algorithm.name,
        expected_environment_metadata=metadata, decode_policy_config=config.algorithm.decode_policy_config)
    saved_policy = config.algorithm.load_policy(stored.policy, runtime.environment_metadata)
    policy_sha256 = stored.artifact_sha256
    del stored, metadata
    policies = {'Naive': FixedPolicy(jnp.zeros((env.num_action_components,), dtype=jnp.float32), runtime.environment_metadata),
                'GradMAP': saved_policy}
    counts = [len(env.device_indices_by_type[name]) for name in DEVICE_TYPES]
    control_types = [env.device_types_list[index] for index in env.controllable_indices_list]
    # A repeated fleet is ordered by feeder. Sorting here changes the displayed
    # rows only; the complete population still executes in its physical order.
    display_order = np.concatenate([np.flatnonzero(np.asarray(control_types) == name)
                                    for name in DEVICE_TYPES]).astype(np.int32)
    np.save(output/'control-display-order.npy', display_order)
    nominal = env.initial_state_arrays(use_random_perturbation=False)
    base_key = jax.random.PRNGKey(config.evaluation_seed)
    initial_physics_key = jax.random.fold_in(base_key, 0)
    initial_policy_key = jax.random.fold_in(base_key, 1)
    physics_key, reset_key = jax.random.split(initial_physics_key)
    reports = {}
    for name in ('Naive', 'GradMAP'):
        directory = output/name.lower()
        directory.mkdir()
        rollout, representatives = compile_dispatch_rollout(
            env, passive_meter_profiles=passive_meter_profiles)
        state, time_step = env.reset_env(reset_key, slice_episode_step(episode.profiles, 0), nominal)
        started = time.perf_counter()
        records = jax.block_until_ready(rollout(policies[name], episode.profiles,
            state, time_step, initial_policy_key, physics_key,
            PolicyEpisodeContext(jnp.int32(day_index), jnp.int32(episode.metadata.source_block_id))))
        seconds = time.perf_counter()-started
        host = jax.device_get(records)
        full_power = host.pop('control_net_power_fraction')
        np.save(directory/'control-net-power-fraction.npy', full_power)
        heatmap, bin_counts = block_mean_heatmap(full_power[:, display_order], counts)
        np.savez_compressed(directory/'heatmap.npz', power_fraction=heatmap, bin_counts=bin_counts)
        del full_power
        write_json_document(directory/'timeseries.json', to_json_value(host))
        assert np.asarray(host['active']).all()
        assert np.asarray(host['network_converged']).all()
        assert np.isfinite(np.asarray(host['network_residual'])).all()
        reports[name] = dict(steps=int(np.asarray(host['active']).sum()),
            economic_cost=float(np.sum(host['cost'], dtype=np.float64)),
            network_failures=int(np.count_nonzero(~np.asarray(host['network_converged']))),
            max_network_residual=float(np.max(host['network_residual'])),
            network_violation_steps={key:int(np.count_nonzero(np.asarray(value)>1e-8))
                                     for key,value in host['network_raw_violation'].items()},
            seconds_including_compile=seconds,
            source_sha256={filename:hashlib.file_digest((directory/filename).open('rb'), 'sha256').hexdigest()
                           for filename in ('timeseries.json','heatmap.npz','control-net-power-fraction.npy')})
        del records, host, rollout, state, time_step
        jax.clear_caches()
        gc.collect()
    report = dict(phase='complete', agents=env.num_agents, global_batch=1,
        dataset=to_json_value(asdict(provider.dataset_identity)),
        episode=to_json_value(asdict(episode.metadata)),
        day_selection=f'Explicit chronological {split} day index {day_index}, fixed before replay; no weight selection.',
        evaluation_seed=config.evaluation_seed, policy_sha256=policy_sha256,
        device_types=DEVICE_TYPES, control_counts=counts,
        representative_device_indices={name:np.asarray(indices).tolist() for name,indices in representatives.items()},
        heatmap_scope='All agents execute together in physical order. Displayed rows use fixed typewise contiguous block means after the recorded display permutation only.',
        control_display_order_sha256=hashlib.sha256((output/'control-display-order.npy').read_bytes()).hexdigest(),
        passive_meter_profiles=passive_meter_profiles,
        power_sign='Import positive: battery charging/heat pump positive; generator production negative in the heatmap.',
        state_scope='Applied physical states after transition. Constraint-event counts retain requested margins before safe clipping.',
        voltage_display_scope="Exclude shared HV nodes from displayed extrema only; all nodes remain in physical constraints.",
        voltage_limits_pu=[float(env.network.feeder.v_min), float(env.network.feeder.v_max)],
        methods=reports, runtime=capture_runtime_provenance(),
        dispatch_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json_document(output/'result.json', report)
    return report
