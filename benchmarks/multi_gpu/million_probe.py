"""Run complete repeated-feeder GradMAP updates on an environment-only GPU mesh."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import jax
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np
import sageflex

from sageflex.algorithm_tools.provenance import capture_runtime_provenance
from sageflex.algorithm_tools.artifacts import (
    environment_metadata_document, save_policy_artifact, write_json_document,
)
from benchmarks.case_study_4.repeated_profiles import build_repeated_runtime
from benchmarks.multi_gpu.probe import initialize_collective, memory, write_report
from benchmarks.multi_gpu import probe




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeders", type=int, default=120)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--episodes", type=int,
        help="Effective episode batch E; defaults to the physical parallel batch B.")
    parser.add_argument("--data-path", type=Path,
        help="Dataset subpath relative to the source checkout's data/ directory.")
    parser.add_argument("--devices", type=int, nargs="*", default=[0, 1],
        help="Selected mesh ordinals; an empty list uses the ordinary single-GPU path.")
    parser.add_argument("--updates", type=int, default=11)
    parser.add_argument("--dual-updates", type=int, default=2,
        help="Declared primal-dual training budget; use 20 for 200 fresh updates.")
    parser.add_argument("--policy-updates-per-dual-update", type=int, default=10,
        help="Fresh primal updates collected before each dual update.")
    parser.add_argument("--process-dual-learning-rate", type=float,
        help="Dual learning rate for soc_step, temp_step, gen_ramp and voltage; terminal rates stay unchanged.")
    parser.add_argument("--save-final", action="store_true",
        help="Save the final learner, policy, episode schedule and training normalization.")
    parser.add_argument("--initialize-collective-first", action="store_true")
    parser.add_argument("--export-hlo", action="store_true",
        help="Request the Python HLO exporter; large programs can exceed its protobuf limit.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "million.json"
    started = time.perf_counter()
    report = {"phase": "configuration", "runtime": capture_runtime_provenance(),
        "scope": "Capacity/continuity probe using the public learner and the declared repeated-profile benchmark provider; not formal learning or serial-state equality.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "probe_source_sha256": hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest(),
        "allocation_environment": {name: os.environ.get(name) for name in (
            "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_ALLOCATOR", "XLA_FLAGS")},
        "feeders": args.feeders, "global_parallel_envs": args.batch,
        "requested_updates": args.updates, "declared_dual_updates": args.dual_updates,
        "save_final_requested": args.save_final,
        "global_episode_batch": args.batch if args.episodes is None else args.episodes,
        "selected_device_ids": args.devices, "updates": [], "phase_seconds": {}, "memory": {}}
    write_report(path, report)
    mesh = (Mesh(np.asarray([jax.local_devices()[i] for i in args.devices]),
                 ("environments",), axis_types=(AxisType.Auto,)) if args.devices else None)
    if args.initialize_collective_first:
        report["phase"] = "initialize_collective"
        write_report(path, report)
        report["early_collective"] = initialize_collective(mesh)
        report["phase"] = "configuration"
        write_report(path, report)
    base_path = args.output / "base-config.py"
    full_path = args.output / "config.py"
    base_path.write_text("from benchmarks.case_study_4.single_device import single_device_config\n"
        f"config=single_device_config(feeders=1,batch={args.batch})\n")
    full_path.write_text("from benchmarks.case_study_4.single_device import single_device_config\n"
        f"config=single_device_config(feeders={args.feeders},batch={args.batch},dual_updates={args.dual_updates})\n"
        f"config['training_device_ids']={tuple(args.devices) if args.devices else None!r}\n"
        f"config['episode_batch_size']={report['global_episode_batch']}\n"
        f"config['policy_updates_per_dual_update']={args.policy_updates_per_dual_update}\n")
    if args.process_dual_learning_rate is not None:
        with full_path.open("a") as stream:
            stream.write("config['dual_learning_rates'].update(" + repr({
                name: args.process_dual_learning_rate
                for name in ("soc_step", "temp_step", "gen_ramp", "voltage")}) + ")\n")
    if args.data_path is not None:
        for config_path in (base_path, full_path):
            with config_path.open("a") as stream:
                stream.write(f"config['data_path']={str(args.data_path)!r}\n")
    base_config = sageflex.load_config(base_path)
    full_config = sageflex.load_config(full_path)
    report["steps_per_environment_per_update"] = full_config.steps_per_environment_per_update
    report["proximal_updates"] = full_config.proximal_updates
    report["policy_updates_per_dual_update"] = full_config.policy_updates_per_dual_update
    report["dual_learning_rates"] = dict(full_config.dual_learning_rates)
    report["phase_seconds"]["configuration"] = time.perf_counter() - started
    report["phase"] = "single_feeder_provider"
    write_report(path, report)
    base_started = time.perf_counter()
    base = sageflex.build_experiment(base_config, purpose="evaluation", config_path=base_path)
    report["phase_seconds"]["single_feeder_provider"] = time.perf_counter() - base_started
    report["dataset"] = {
        "content_sha256": base.episode_provider.dataset_identity.content_sha256,
        "training_episodes": base.episode_provider.get_split_episode_count("train"),
        "test_episodes": base.episode_provider.get_split_episode_count("test"),
    }
    report["phase"] = "repeated_environment"
    write_report(path, report)
    built = time.perf_counter()
    with build_repeated_runtime(full_config, base.episode_provider, data_split="train") as runtime:
        report["phase_seconds"]["repeated_environment"] = time.perf_counter() - built
        env = runtime.environment
        report.update(agents=env.num_agents, physical_devices=env.num_devices,
            nodes=len(env.network.feeder.pf_model.case["node_names"]),
            profile_mapping_sha256=runtime.episode_provider.metadata["effective_profile_plan"]["sha256"],
            base_environment_retained=True)
        assert env.num_agents == env.num_devices == 8500 * args.feeders
        report["phase"] = "learner_construction"
        write_report(path, report)
        built = time.perf_counter()
        learner = full_config.algorithm.build_learner(full_config, env)
        if args.save_final:
            assert learner.total_updates == args.updates
        owner = learner.update.__self__
        report["phase_seconds"]["learner_construction"] = time.perf_counter() - built
        report["memory"]["construction"] = memory()
        report["phase"] = "initialization"
        write_report(path, report)
        built = time.perf_counter()
        state = jax.block_until_ready(learner.initialize(jax.random.PRNGKey(full_config.seed)))
        report["memory"]["default_device_initialization"] = memory()
        placement = NamedSharding(mesh, PartitionSpec()) if mesh is not None else jax.local_devices()[0]
        state = jax.device_put(state, placement)
        jax.block_until_ready(state)
        report["phase_seconds"]["initialization"] = time.perf_counter() - built
        report["parameter_count"] = sum(a.size for a in jax.tree.leaves(state.params))
        report["memory"]["replicated_initialization"] = memory()
        iterator = runtime.episode_provider.batches(split="train", batch_size=report["global_episode_batch"],
            seed=full_config.training_episode_order_seed, shuffle=True, repeat=True)
        try:
            batch = next(iterator)
            report["provider_shapes"] = {jax.tree_util.keystr(p): list(a.shape)
                                         for p, a in jax.tree.leaves_with_path(batch.profiles)}
            report["phase"] = "compile_and_discarded_warmup"
            write_report(path, report)
            built = time.perf_counter()
            warmed = jax.block_until_ready(learner.update(state, batch.profiles))
            report["phase_seconds"]["compile_and_discarded_warmup"] = time.perf_counter() - built
            del warmed
            report["memory"]["after_warmup"] = memory()
            write_json_document(args.output / "warmup-complete.json",
                {"seconds": report["phase_seconds"]["compile_and_discarded_warmup"]})
            for index in range(args.updates):
                received = time.perf_counter()
                if index:
                    batch = next(iterator)
                built = time.perf_counter()
                state, metrics = jax.block_until_ready(learner.update(state, batch.profiles))
                finished = time.perf_counter()
                seconds = finished - built
                named = dict(zip(learner.metric_names, np.asarray(metrics.metric_values).tolist(), strict=True))
                record = {"update": index + 1, "seconds": seconds, "metrics": named,
                    "provider_seconds": built - received,
                    "provider_and_update_seconds": finished - received,
                    "source_block_ids": [m.source_block_id for m in batch.metadata],
                    "cache_size": owner._compiled_update._cache_size(), "memory": memory()}
                report["updates"].append(record)
                report["phase"] = "updates"
                write_report(path, report)
                assert int(state.update_count) == index + 1
                assert int(state.opt_state[1][0].count) == (index + 1) * full_config.proximal_updates
                assert named["invalid_environment_gradient_fraction"] == 0
                assert named["rejected_environment_gradient_fraction"] == 0
                assert record["cache_size"] == 1
            assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(state))
            if mesh is not None:
                assert all(a.sharding.is_fully_replicated and len(a.addressable_shards) == len(args.devices)
                           for a in jax.tree.leaves(state))
            report.update(phase="training_complete" if args.save_final else "complete", finite_replicated_state=True,
                median_update_seconds=float(np.median([u["seconds"] for u in report["updates"]])),
                env_steps_per_second=report["global_episode_batch"] * full_config.steps_per_environment_per_update
                    / float(np.median([u["seconds"] for u in report["updates"]])),
                nonzero_final_multipliers=bool(np.any(np.asarray(state.constraint_multipliers) > 0)),
                total_seconds=time.perf_counter() - started)
            write_report(path, report)
            if args.save_final:
                report["phase"] = "save_final_artifacts"
                write_report(path, report)
                host_state = jax.device_get(state)
                checkpoint = args.output / "learner-final.msgpack"
                checkpoint.write_bytes(learner.serialize_state(host_state))
                write_json_document(args.output / "episode-schedule.json", asdict(iterator.snapshot()))
                artifact = learner.export_policy(state, runtime.environment_metadata)
                save_policy_artifact(args.output / "final-policy.msgpack", artifact,
                    environment_metadata=environment_metadata_document(runtime.environment_metadata))
                np.savez(args.output / "normalization.npz",
                    **runtime.episode_provider.get_normalization_stats("train"))
                report.update(phase="complete", final_artifacts_saved=True,
                    completed_adam_steps=int(host_state.opt_state[1][0].count),
                    total_seconds=time.perf_counter() - started)
                write_report(path, report)
            if args.export_hlo:
                export = {"phase": "compiled_graph_export"}
                write_report(args.output / "graph-export.json", export)
                compiled = owner._compiled_update.lower(state, batch.profiles).compile()
                hlo_path = args.output / "optimized.hlo.txt"
                hlo_path.write_text(compiled.as_text())
                with hlo_path.open('rb') as stream:
                    export["optimized_hlo_sha256"] = hashlib.file_digest(stream, 'sha256').hexdigest()
                export.update(phase="complete", compiled_memory=str(compiled.memory_analysis()))
                write_report(args.output / "graph-export.json", export)
        finally:
            iterator.close()


if __name__ == "__main__":
    main()
