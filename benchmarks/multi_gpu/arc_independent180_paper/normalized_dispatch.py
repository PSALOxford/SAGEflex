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
from sageflex.viz_tools.dispatch import build_power_bins
from benchmarks.case_study_4.fixed_actions import FixedPolicy


DEVICE_TYPES = ('battery', 'heat_pump', 'gen')


def compile_dispatch_rollout(env, *, passive_meter_profiles=False):
    """Run all agents together and retain actual power, states and network signals."""
    controlled = jnp.asarray(env.controllable_indices, dtype=jnp.int32)
    ratings = env.max_power_list[controlled]
    np.testing.assert_array_equal(np.asarray(env.controllable_indices),np.arange(env.num_devices))
    summarize, bin_counts = build_power_bins([np.asarray(env.device_indices_by_type[k]) for k in DEVICE_TYPES])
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
        normalized_agent = {}
        normalized_total = jnp.asarray(0.0, dtype=jnp.float32)
        for name in env.agent_constraint_names:
            applicable = agent_constraints.agent_applicability[name]
            magnitude = jnp.sum(jnp.where(applicable,
                agent_constraints.normalised_agent_violations[name], 0.0)) / env.agent_constraint_denoms[name]
            normalized_agent[name] = magnitude
            normalized_total = normalized_total + magnitude
        for name in env.global_constraint_names:
            normalized_total = normalized_total + jnp.where(
                agent_constraints.global_applicability[name],
                agent_constraints.normalised_global_violations[name], 0.0)
        return dict(
            agent_normalized_violation=normalized_agent,
            normalized_constraint_violation=normalized_total,
            agent_applicable_events={name:jnp.count_nonzero(agent_constraints.agent_applicability[name])
                                     for name in env.agent_constraint_names},
            # Applied import-positive control-device power, excluding passives.
            control_power_heatmap=summarize(telemetry["device_net_load_kW"][controlled] / ratings),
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

    return rollout, representatives, bin_counts




