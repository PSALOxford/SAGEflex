"""Screen physical battery-to-network responses on training profiles only."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex


def screen(config_path, output):
    config = sageflex.load_config(config_path)
    output.mkdir(parents=True, exist_ok=True)
    with sageflex.build_experiment(config, purpose="training") as runtime:
        env = runtime.environment
        key = jax.random.PRNGKey(1001)
        initial = env.initial_state_arrays(use_random_perturbation=False)
        coupled = hasattr(env.network, "transmission")
        # One-hour interventions from the same half-full battery states.
        commands = jnp.asarray([[0., 0., 0.],
                               [0., -.8, .8], [0., .8, -.8],
                               [.8, .8, .8], [-.8, -.8, -.8]] +
                              [list(sign * .05 * np.eye(3)[i])
                               for i in range(3) for sign in (1, -1)], dtype=jnp.float32)

        @jax.jit
        def response(profiles):
            state, _ = env.reset_env(key, profiles, initial)

            def step(command):
                transition = env.step_env(key, state, command, profiles)
                flow = transition.telemetry_context.power_flow_output
                measured = flow.measurements
                distribution = measured.distribution if coupled else measured
                signals = dict(converged=flow.status.converged,
                               voltage=distribution.bus_voltage_pu,
                               meter_voltage=distribution.meter_voltage_pu)
                if coupled:
                    signals["current"] = measured.transmission.line_current_A
                    signals["transmission_voltage"] = measured.transmission.bus_voltage_pu
                return signals

            return jax.vmap(step)(commands)

        days = []
        for day in range(runtime.episode_provider.get_split_episode_count("train")):
            episode = runtime.episode_provider.get_episode(split="train", index=day)
            hours = [jax.device_get(response(jax.tree.map(jnp.asarray, episode.step(hour))))
                     for hour in range(config.episode_length)]
            days.append(jax.tree.map(lambda *arrays: np.stack(arrays), *hours))
        traces = jax.tree.map(lambda *arrays: np.stack(arrays), *days)
        np.savez_compressed(output / "responses.npz", **traces, commands=commands)
        print("All training/intervention solves converged:", bool(np.all(traces["converged"])), flush=True)
        print("Zero-battery maximum voltage:", np.max(traces["voltage"][:, :, 0]), flush=True)
        sensitivity = (traces["meter_voltage"][:, :, 5::2] - traces["meter_voltage"][:, :, 6::2]) / 30.
        print("Noon dV/dP, command rows, meter columns:", sensitivity[0, 12], flush=True)
        if coupled:
            network = env.network.transmission
            branches = np.stack([np.asarray(network.bus_ids)[np.asarray(index)]
                                 for index in (network.branch_from, network.branch_to)], axis=-1)
            np.savez(output / "branches.npz", buses=branches, limits_A=network.line_current_limits_A)
            current = traces["current"].max(axis=-1)
            derivative = (current[:, :, 5::2] - current[:, :, 6::2]) / 30.
            candidates = []
            for branch, buses in enumerate(branches):
                for hour in (8, 12, 17, 19, 21):
                    effect = derivative[0, hour, :, branch]
                    if effect.min() < -.005 and effect.max() > .005:
                        entry = dict(branch=branch, buses=buses.tolist(), hour=hour,
                                     baseline_A=float(current[0, hour, 0, branch]),
                                     amperes_per_kW=effect.tolist(),
                                     reverse_pair_A=current[0, hour, 1:3, branch].tolist())
                        candidates.append(entry)
                        print(entry, flush=True)
            (output / "opposite-responses.json").write_text(json.dumps(candidates, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    screen(args.config, args.output)
