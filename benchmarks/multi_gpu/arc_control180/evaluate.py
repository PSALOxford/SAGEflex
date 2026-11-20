"""Score a new native run and save compact, chronological dispatch records."""

import argparse
from functools import partial
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import sageflex

from benchmarks.case_study_4.fixed_actions import FixedPolicy
from sageflex.algorithm_tools.artifacts import RunBundle, write_json_document
from sageflex.algorithm_tools.provenance import to_json_value
from sageflex.evaluation.policy import evaluate_policy
from sageflex.evaluation.rollouts import iter_policy_records
from sageflex.evaluation.runs import load_selected_policy, verify_run_compatibility
from sageflex.viz_tools.dispatch import build_power_bins


def dispatch_recorder(env, *, raw_power=False):
    """Reduce display arrays on device; retain every device in the physics."""
    groups = [np.asarray(env.device_indices_by_type[name])
              for name in ("battery", "heat_pump", "gen")]
    power_bins, counts = build_power_bins(groups)
    feeder = env.network.feeder
    names = np.asarray(feeder.pf_model.case["node_names"], dtype=str)[3:]
    monitored = np.asarray(feeder.energised_phase_indices)
    displayed = monitored[~np.char.startswith(names[monitored], "HVMV_SUB_HSB.")]
    phases = np.asarray(feeder.phase_ids)
    phase_rows = [jnp.asarray(displayed[phases[displayed] == phase]) for phase in range(3)]

    def record(previous, current, time_step, actions, telemetry):
        fraction = telemetry["device_net_load_kW"] / env.max_power_list
        voltage = telemetry["distribution_bus_voltage_pu"]
        records = dict(
            power_fraction=power_bins(fraction),
            phase_voltage_min=jnp.stack([jnp.min(voltage[rows]) for rows in phase_rows]),
            phase_voltage_max=jnp.stack([jnp.max(voltage[rows]) for rows in phase_rows]),
            cost=jnp.sum(time_step.costs.raw_agent) + time_step.costs.raw_global_extra,
            voltage_violation=time_step.constraints.normalised_global_violations["voltage"],
            network_converged=telemetry["network_solver_converged"],
            network_residual=telemetry["network_solver_residual"],
            battery_soc=jnp.sum(current.stored_energy_kWh[groups[0]], dtype=jnp.float64)
                / jnp.sum(env.capacity_list[groups[0]], dtype=jnp.float64),
            temperature=jnp.mean(current.indoor_temperature_degC[groups[1]]),
            generation_kW=-jnp.sum(telemetry["device_net_load_kW"][groups[2]], dtype=jnp.float64),
        )
        if raw_power:
            records["control_net_power_fraction"] = fraction[env.controllable_indices]
        return records

    return record, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--days", type=int, nargs="+", default=[8, 17, 25])
    parser.add_argument("--raw-power", action="store_true")
    args = parser.parse_args()
    bundle = RunBundle.open(args.run)
    config_path = bundle.path / "config.py"
    config = sageflex.load_config(config_path)
    dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
    with sageflex.build_experiment(
        config, purpose="evaluation", config_path=config_path,
        data_path=dataset["local_path"], saved_split_episode_ids=dataset["split_episode_ids"],
    ) as runtime:
        verify_run_compatibility(bundle, runtime)
        policy, policy_path, policy_sha = load_selected_policy(bundle, runtime)
        env = runtime.environment
        nominal = env.initial_state_arrays(use_random_perturbation=False)
        recorder, bin_counts = dispatch_recorder(env, raw_power=args.raw_power)
        episodes = partial(runtime.episode_provider.batches, split="test",
                           batch_size=1, seed=config.evaluation_seed, shuffle=False, repeat=False)
        policies = dict(naive=FixedPolicy(jnp.zeros(env.num_action_components), runtime.environment_metadata),
                        gradmap=policy)
        for name, controller in policies.items():
            output = bundle.path / "dispatch" / name
            output.mkdir(parents=True, exist_ok=True)
            evaluation = evaluate_policy(
                env, controller, episodes, evaluation_seeds=(config.evaluation_seed,),
                initial_state_arrays=nominal, deterministic=True,
                constraint_mode=config.constraint_mode, constraint_penalties=config.constraint_penalties,
            )
            write_json_document(output / "evaluation.json", dict(
                evaluation=to_json_value(evaluation), nominal_reset=True,
                policy=str(policy_path) if name == "gradmap" else "zero controls",
                policy_sha256=policy_sha if name == "gradmap" else None,
                voltage_display="HV excluded from display only; all conductors remain constrained",
            ))
            for day, records in iter_policy_records(
                env, controller, evaluation_seed=config.evaluation_seed,
                episode_indices=args.days, deterministic=True, initial_state_arrays=nominal,
                include_grid_telemetry=True, record_step=recorder,
            ):
                np.savez_compressed(output / f"day-{day:02d}.npz", bin_counts=bin_counts, **records)


if __name__ == "__main__":
    main()
