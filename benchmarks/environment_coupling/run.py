"""Train matched site policies and save physical traces with native SAGEflex APIs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import sageflex
from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.evaluation.policy import FixedPolicy
from sageflex.evaluation.rollouts import iter_policy_records, scan_policy_episode
from sageflex.evaluation.runs import open_evaluation_runtime, load_selected_policy


def record_step(previous, state, time_step, actions, telemetry):
    return dict(**telemetry, command=actions,
                agent_violations=time_step.constraints.normalised_agent_violations,
                raw_violations=time_step.constraints.raw_global_violations,
                normalized_violations=time_step.constraints.normalised_global_violations)


def flatten_record(record):
    return {key if not isinstance(values, dict) else f"{key}_{name}": array
            for key, values in record.items()
            for name, array in (values.items() if isinstance(values, dict) else [("", values)])}


def scout(config_path, output, sensitivity_only=False):
    """Use training days only to inspect zero-battery margins and sensitivities."""
    config = sageflex.load_config(config_path)
    with sageflex.build_experiment(config, purpose="training") as runtime:
        env, provider = runtime.environment, runtime.episode_provider
        initial = env.initial_state_arrays(use_random_perturbation=False)
        policy = FixedPolicy(jnp.zeros(3, dtype=jnp.float32), metadata=None)
        include_grid = config.environment.__name__ != "HEMS"

        @jax.jit
        def rollout(profiles):
            key = jax.random.PRNGKey(1001)
            first = jax.tree.map(lambda values: values[..., 0], profiles)
            state, time_step = env.reset_env(key, first, initial)
            _, (_, trace) = scan_policy_episode(
                env, policy, state, time_step, (), key, key, profiles,
                deterministic=True, record_step=record_step,
                include_grid_telemetry=include_grid,
            )
            return trace

        output.mkdir(parents=True, exist_ok=True)
        network = env.network
        if include_grid:
            distributions = network.distributions if hasattr(network, "distributions") else (network,)
            for index, feeder in enumerate(distributions):
                print("Feeder", index, feeder.feeder.agent_net_indices, flush=True)
                print(feeder.feeder.pf_model.bus_df[["name", "connect"]].to_string(), flush=True)
        if hasattr(network, "transmission"):
            trans = network.transmission
            np.savez(output / "transmission.npz", limits_A=trans.line_current_limits_A,
                     from_bus=np.asarray(trans.bus_ids)[np.asarray(trans.branch_from)],
                     to_bus=np.asarray(trans.bus_ids)[np.asarray(trans.branch_to)])
        print("SPLITS", provider.dataset_splits, flush=True)
        (output / "config-source.py").write_bytes(config_path.with_name("config.py").read_bytes())
        days = (() if sensitivity_only else
                np.unique(np.linspace(0, provider.get_split_episode_count("train") - 1, 12, dtype=int)))
        for day in days:
            episode = provider.get_episode(split="train", index=day)
            trace = jax.device_get(rollout(jax.tree.map(jnp.asarray, episode.profiles)))
            np.savez_compressed(output / f"train_{day:03d}.npz", **flatten_record(trace))
            print(day, "PCC", np.min(trace["substation_power_kW"]),
                  np.max(trace["substation_power_kW"]),
                  "converged", np.mean(trace["network_solver_converged"]),
                  "grid violation", {k: float(np.sum(v)) for k, v in trace["normalized_violations"].items()}, flush=True)
        # Six paired one-step perturbations use one identical noon state.
        episode = provider.get_episode(split="train", index=0)
        noon = jax.tree.map(jnp.asarray, episode.step(round(12 / config.dt)))
        key = jax.random.PRNGKey(1001)
        state, _ = env.reset_env(key, noon, initial)

        @jax.jit
        def response(command):
            transition = env.step_env(key, state, command, noon)
            measurements = transition.telemetry_context.power_flow_output.measurements
            response = dict(pcc=transition.next_state.substation_p_kW)
            if include_grid:
                distribution = measurements.distribution if hasattr(measurements, "distribution") else measurements
                response["voltage"] = distribution.meter_voltage_pu
            if hasattr(measurements, "transmission"):
                response["current"] = measurements.transmission.line_current_A
            return response

        differences = []
        for agent in range(3):
            plus = response(jnp.zeros(3, dtype=jnp.float32).at[agent].set(.05))
            minus = response(jnp.zeros(3, dtype=jnp.float32).at[agent].set(-.05))
            differences.append(jax.tree.map(lambda p, m: (p - m) / 30., plus, minus))
        sensitivity = jax.tree.map(lambda *arrays: np.stack(arrays), *differences)
        np.savez(output / "sensitivity-per-kW.npz", **sensitivity)


def evaluate(run_directory, output, split="test"):
    """Report all held-out days, retaining individual power and physical margins."""
    output.mkdir(parents=True, exist_ok=True)
    if split == "test":
        evaluation = sageflex.evaluate(run_directory, evaluation_seeds=(1001,), nominal_reset=True)
        (output / "evaluation.json").write_text(json.dumps(asdict(evaluation), indent=2) + "\n")
    bundle = RunBundle.open(run_directory)
    context = (sageflex.build_experiment(sageflex.load_config(bundle.path / "config.py"), purpose="training")
               if split == "validation" else open_evaluation_runtime(bundle))
    with context as runtime:
        env = runtime.environment
        policy, _, _ = load_selected_policy(bundle, runtime)
        include_grid = runtime.config.environment.__name__ != "HEMS"

        def record_with_interventions(previous, state, time_step, actions, telemetry):
            trace = record_step(previous, state, time_step, actions, telemetry)
            if not include_grid:
                return trace

            def remove_action(agent):
                # Keep the learned pre-action state and every other command.
                devices = env.device_step(previous, actions.at[agent].set(0.))
                meters = env.aggregate_agent_metrics(previous, devices.buffers)
                reactive = env.mapping.sum_device_values_to_agents(
                    env.device_q_over_p * devices.buffers.net_load_contributions)
                _, flow, _ = env.network_step(previous, meters.net_load, reactive)
                measurements = flow.measurements
                if hasattr(measurements, "transmission"):
                    return dict(converged=flow.status.converged,
                                current=measurements.transmission.line_current_A,
                                bus_voltage=measurements.distribution.bus_voltage_pu,
                                voltage=measurements.distribution.meter_voltage_pu)
                return dict(converged=flow.status.converged,
                            bus_voltage=measurements.bus_voltage_pu,
                            voltage=measurements.meter_voltage_pu)

            trace["without_action"] = jax.vmap(remove_action)(jnp.arange(3))
            return trace

        if split == "validation":
            initial = env.initial_state_arrays(use_random_perturbation=False)

            @jax.jit
            def replay(profiles):
                key = jax.random.PRNGKey(1001)
                first = jax.tree.map(lambda array: array[..., 0], profiles)
                state, time_step = env.reset_env(key, first, initial)
                _, (_, trace) = scan_policy_episode(
                    env, policy, state, time_step, policy.initial_state(()), key, key, profiles,
                    deterministic=True, record_step=record_with_interventions,
                    include_grid_telemetry=runtime.config.environment.__name__ != "HEMS")
                return trace

            for day in range(runtime.episode_provider.get_split_episode_count(split)):
                episode = runtime.episode_provider.get_episode(split=split, index=day)
                trace = jax.device_get(replay(jax.tree.map(jnp.asarray, episode.profiles)))
                np.savez_compressed(output / f"validation_{day:03d}.npz", **flatten_record(trace))
            return
        days = tuple(range(runtime.episode_provider.get_split_episode_count("test")))
        for day, record in iter_policy_records(
            env, policy, evaluation_seed=1001, episode_indices=days, deterministic=True,
            record_step=record_with_interventions,
            initial_state_arrays=env.initial_state_arrays(use_random_perturbation=False),
            include_grid_telemetry=runtime.config.environment.__name__ != "HEMS",
        ):
            np.savez_compressed(output / f"test_{day:03d}.npz", **flatten_record(record))
            print("Saved held-out day", day, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scout", "sensitivity", "train", "evaluate", "validate"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode in ("scout", "sensitivity"):
        scout(args.path, args.output, sensitivity_only=args.mode == "sensitivity")
    elif args.mode == "train":
        from sageflex.algorithm_tools.training import run_training
        training = run_training(sageflex.load_config(args.path), output_directory=args.output)
        print("Run:", training.run_directory, flush=True)
    else:
        evaluate(args.path, args.output, split="validation" if args.mode == "validate" else "test")
