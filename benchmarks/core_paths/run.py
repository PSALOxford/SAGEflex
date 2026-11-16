"""Measure full-device construction, update and evaluation through public paths.

Run this file in separate processes with different PYTHONPATH source roots.
Use identical config, arguments, GPU and cache state for a paired comparison.
Output arrays are correctness evidence, not just reduced timing workloads.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np

import sageflex
from sageflex.algorithm_tools.provenance import (
    capture_runtime_provenance,
    to_json_value,
)
from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.algorithm_tools.artifacts import (
    environment_metadata_document,
    save_policy_artifact,
    load_policy_artifact,
)
from sageflex.data.scenario import EpisodeBatchWithMetadata
from sageflex.evaluation.policy import evaluate_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-path", default="test")
    parser.add_argument("--agents", type=int)
    parser.add_argument("--network", help="Override only the configured network name.")
    parser.add_argument("--policy-from", type=Path)
    parser.add_argument(
        "--solver", choices=("native_bicgstab", "native_gmres", "spineax_cudss")
    )
    parser.add_argument("--construction-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = sageflex.load_config(args.config)
    fleet = deepcopy(config.agent_configs)
    if args.agents is not None:
        fleet = [
            dict(deepcopy(fleet[index % len(fleet)]), agent_name=f"agent_{index}")
            for index in range(args.agents)
        ]
    assignment = deepcopy(config.profile_assignments)
    assignment["assignment"]["agents"] = "shared"
    assignment["assignment"]["devices"] = {
        name: "shared" for name in assignment["assignment"].get("devices", {})
    }
    config = replace(
        config,
        agent_configs=fleet,
        profile_assignments=assignment,
        data_path=args.data_path,
        num_parallel_envs=2,
        validation_fraction=0.0,
        test_fraction=0.25,
        network_name=args.network or config.network_name,
    )
    if args.solver is not None:
        options = dict(config.environment_options)
        options["environment_parameters"] = replace(
            options["environment_parameters"],
            distribution_power_flow="implicit_zbus",
            distribution_linear_solver=args.solver,
        )
        config = replace(config, environment_options=options)
    report = dict(
        source=sageflex.__file__,
        runtime=capture_runtime_provenance(),
        config=str(args.config),
        agents=len(fleet),
    )
    source_root = Path(sageflex.__file__).parent
    source_hashes = {
        str(path.relative_to(source_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(source_root.rglob("*.py"))
    }
    report["source_tree_sha256"] = hashlib.sha256(
        json.dumps(source_hashes, sort_keys=True).encode()
    ).hexdigest()
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    (args.output / "source.json").write_text(json.dumps(source_hashes, indent=2) + "\n")
    started = time.perf_counter()
    with sageflex.build_experiment(config, purpose="evaluation") as runtime:
        env, provider = runtime.environment, runtime.episode_provider
        jax.block_until_ready(env.max_power_list)
        report.update(
            construction_seconds=time.perf_counter() - started,
            physical_devices=env.num_devices,
            cache_hit=provider.profile_cache_hit,
        )
        report.update(
            runtime=capture_runtime_provenance(),
            algorithm=config.algorithm.name,
            network_name=config.network_name,
            data_path=args.data_path,
            solver=args.solver,
            dataset_identity=asdict(provider.dataset_identity),
            profile_cache_key=provider.cache_key,
            split_episode_ids={
                name: list(map(int, provider.get_split_episode_ids(name)))
                for name in ("train", "test")
            },
        )
        metadata = {
            name: np.asarray(getattr(env, name))
            for name in (
                "max_power_list",
                "capacity_list",
                "hp_setpoint_list",
                "hp_deadband_list",
                "device_to_agent",
                "device_type_codes",
                "device_net_indices",
                "device_local_cost_bounds",
                "net_load_power_bounds",
                "device_raw_constraint_bounds",
                "device_normalised_constraint_bounds",
                "raw_agent_constraint_violation_bounds",
                "normalised_agent_constraint_violation_bounds",
                "agent_net_load_abs_bounds",
                "agent_q_abs_bounds",
            )
        }
        metadata.update(provider.get_normalization_stats("train"))
        np.savez(args.output / "metadata.npz", **metadata)
        if not args.construction_only:
            episode = provider.get_episode(split="test", index=0)
            first = slice_episode_step(episode.profiles, 0)
            state, _ = env.reset_env(jax.random.PRNGKey(11), first)
            actions = (
                jnp.linspace(-0.3, 0.4, env.num_action_components, dtype=jnp.float32)
                if config.action_type == "continuous"
                else jnp.zeros(env.num_action_components, dtype=jnp.int32)
            )

            @jax.jit
            def trajectory(initial):
                def step(previous, index):
                    candidate, time_step, converged = env.step_arrays(
                        jax.random.fold_in(jax.random.PRNGKey(12), index),
                        previous,
                        actions,
                        slice_episode_step(episode.profiles, index),
                    )
                    return candidate, (candidate, time_step, converged)

                return jax.lax.scan(
                    step,
                    initial,
                    jnp.minimum(
                        jnp.arange(1, env.episode_length + 1),
                        env.episode_length - 1,
                    ),
                )[1]

            physical_trace = jax.block_until_ready(trajectory(state))
            np.savez(
                args.output / "trajectory.npz",
                **{
                    f"leaf_{index}": np.asarray(leaf)
                    for index, leaf in enumerate(jax.tree.leaves(physical_trace))
                },
            )
            if config.action_type == "continuous":

                def objective(command):
                    _, time_step, _ = env.step_arrays(
                        jax.random.PRNGKey(12),
                        state,
                        command,
                        slice_episode_step(episode.profiles, 1),
                    )
                    return (
                        jnp.sum(time_step.costs.raw_agent)
                        + sum(
                            jnp.sum(margin)
                            for margin in time_step.constraints.normalised_agent_violations.values()
                        )
                        + sum(
                            time_step.constraints.normalised_global_violations.values()
                        )
                    )

                np.save(
                    args.output / "action-gradient.npy",
                    jax.jit(jax.grad(objective))(actions),
                )

            learner = config.algorithm.build_learner(config, env)
            learner_state = jax.device_put(
                learner.initialize(jax.random.PRNGKey(config.seed))
            )
            batch = next(
                provider.batches(
                    split="train", batch_size=2, seed=23, shuffle=True, repeat=False
                )
            )
            started = time.perf_counter()
            jax.block_until_ready(learner.update(learner_state, batch.profiles))
            report["update_compile_warm_seconds"] = time.perf_counter() - started
            durations = []
            for _ in range(3):
                started = time.perf_counter()
                updated, metrics = jax.block_until_ready(
                    learner.update(learner_state, batch.profiles)
                )
                durations.append(time.perf_counter() - started)
            report["update_seconds"] = durations
            report["training_metrics"] = dict(
                zip(learner.metric_names, np.asarray(metrics.metric_values).tolist())
            )
            np.savez(
                args.output / "updated-parameters.npz",
                **{
                    f"leaf_{index}": np.asarray(leaf)
                    for index, leaf in enumerate(jax.tree.leaves(updated.params))
                },
            )
            policy = learner.build_policy(updated)
            metadata_document = environment_metadata_document(
                runtime.environment_metadata
            )
            save_policy_artifact(
                args.output / "policy.msgpack",
                learner.export_policy(updated, runtime.environment_metadata),
                environment_metadata=metadata_document,
            )
            if args.policy_from is not None:
                saved = load_policy_artifact(
                    args.policy_from,
                    expected_algorithm=config.algorithm.name,
                    expected_environment_metadata=metadata_document,
                    decode_policy_config=config.algorithm.decode_policy_config,
                )
                policy = config.algorithm.load_policy(
                    saved.policy, runtime.environment_metadata
                )
                report["evaluation_policy_sha256"] = saved.artifact_sha256
            batches = [
                EpisodeBatchWithMetadata(
                    jax.tree.map(lambda array: array[None], episode.profiles),
                    (episode.metadata,),
                )
            ]
            for index in range(3):
                started = time.perf_counter()
                result = evaluate_policy(
                    env,
                    policy,
                    batches,
                    evaluation_seeds=(47,),
                    constraint_mode=config.constraint_mode,
                    constraint_penalties=config.constraint_penalties,
                )
                report.setdefault("evaluation_seconds", []).append(
                    time.perf_counter() - started
                )
            report["evaluation"] = to_json_value(asdict(result.aggregate))
        report["max_host_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.output / "result.json").write_text(
        json.dumps(to_json_value(report), indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                name: value
                for name, value in report.items()
                if name.endswith("_seconds")
                or name in ("agents", "physical_devices", "cache_hit")
            }
        )
    )


if __name__ == "__main__":
    main()
