"""Run complete repeated-feeder GradMAP updates on an environment-only GPU mesh."""

import argparse
from dataclasses import asdict, replace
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
    environment_metadata_document, load_checkpoint, save_policy_artifact, write_json_document,
)
from benchmarks.case_study_4.repeated_profiles import build_repeated_runtime
from benchmarks.case_study_4.single_device import single_device_config
from benchmarks.case_study_4.independent_feeders import (
    build_independent_runtime, independent_device_config,
    fleet_sample_arrays, fleet_sampling_manifest,
)
from benchmarks.multi_gpu.arc_control180.shared_weather import SharedWeatherSingleDeviceDistNetEnv
from benchmarks.multi_gpu.probe import initialize_collective, memory, write_report
from benchmarks.multi_gpu.checkpoint_training import checkpoint_identity, save_training_checkpoint
from benchmarks.multi_gpu import probe, checkpoint_training
from benchmarks.multi_gpu.arc_control180 import shared_weather




def weather_config(*, capacity_multiplier=1.8, fleet='repeated', fleet_seed=42, **settings):
    """Keep passive ratings fixed while scaling controls and sharing weather."""
    if fleet == 'independent':
        config = independent_device_config(fleet_seed=fleet_seed, **settings)
    else:
        config = single_device_config(**settings)
    parameters = config['environment_options']['environment_parameters']
    config['environment_options']['environment_parameters'] = replace(
        parameters, capacity_scale=parameters.capacity_scale * capacity_multiplier,
        feeder_base_load_scale=.4,
    )
    config['environment'] = SharedWeatherSingleDeviceDistNetEnv
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeders", type=int, default=120)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument('--variant', choices=('repeated180', 'repeated220', 'independent180'),
        default='repeated180', help='The original fleet, control multiplier and anomaly policy.')
    parser.add_argument("--fleet-seed", type=int, default=42)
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
    parser.add_argument("--checkpoint-every", type=int, default=10,
        help="Save complete state every this many fresh updates, keeping the latest two.")
    parser.add_argument("--resume-checkpoint", type=Path,
        help="Explicit saved checkpoint; write the continuation to a new output directory.")
    args = parser.parse_args()
    from benchmarks.multi_gpu import checkpointed_weather as factory_source
    capacity_multiplier, fleet, gradient_anomalies = {
        'repeated180': (1.8, 'repeated', 'error'),
        'repeated220': (2.2, 'repeated', 'warn'),
        'independent180': (1.8, 'independent', 'warn'),
    }[args.variant]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "million.json"
    started = time.perf_counter()
    report = {"phase": "configuration", "runtime": capture_runtime_provenance(),
        "scope": "Capacity/continuity probe using the public learner and the declared repeated-profile benchmark provider; not formal learning or serial-state equality.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "support_source_sha256": {
            module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (probe, checkpoint_training, factory_source, shared_weather)},
        "variant": args.variant, "fleet": fleet, "gradient_anomalies": gradient_anomalies,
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
    common = dict(batch=args.batch, capacity_multiplier=capacity_multiplier,
                  fleet=fleet, fleet_seed=args.fleet_seed)
    if args.data_path is not None:
        common['data_path'] = str(args.data_path)
    base_path.write_text(
        "from benchmarks.multi_gpu.checkpointed_weather import weather_config\n"
        f"config = weather_config(feeders=1, **{common!r})\n")
    full_path.write_text(
        "from benchmarks.multi_gpu.checkpointed_weather import weather_config\n"
        f"config = weather_config(feeders={args.feeders}, dual_updates={args.dual_updates}, **{common!r})\n"
        f"config['training_device_ids'] = {tuple(args.devices) if args.devices else None!r}\n"
        f"config['episode_batch_size'] = {report['global_episode_batch']}\n"
        f"config['policy_updates_per_dual_update'] = {args.policy_updates_per_dual_update}\n")
    if args.process_dual_learning_rate is not None:
        with full_path.open("a") as stream:
            stream.write("config['dual_learning_rates'].update(" + repr({
                name: args.process_dual_learning_rate
                for name in ("soc_step", "temp_step", "gen_ramp", "voltage")}) + ")\n")
    weather_path = Path(shared_weather.__file__)
    base_config = sageflex.load_config(base_path)
    full_config = sageflex.load_config(full_path)
    report["physical_variant"] = {
        "baseline_controllable_capacity_scale": .012 * 100000 / 8500,
        "controllable_capacity_multiplier": capacity_multiplier,
        "environment_parameters": asdict(full_config.environment_options["environment_parameters"]),
        "passive_demand_and_pv_ratings_unchanged": True,
    }
    report["shared_weather_observation"] = {
        "source": "Current normalized heat-pump outdoor-temperature feature; profile assignment is shared.",
        "agents": "all", "feature_index": 5, "observation_width": 8,
        "weather_source_sha256": hashlib.sha256(weather_path.read_bytes()).hexdigest(),
        "battery_curves": "Unchanged per-battery seed42 samples within each feeder; feeder copies retain identical curves.",
    }
    report["steps_per_environment_per_update"] = full_config.steps_per_environment_per_update
    if fleet == 'independent':
        report['scope'] = ('Independent physical feeder fleets with the original chronological '
                           'source bank and shared current weather; environment parallelism only.')
        samples = fleet_sample_arrays(full_config.agent_configs)
        report['fleet_sampling'] = fleet_sampling_manifest(samples, args.fleet_seed)
        assert all(count == args.feeders for count in report['fleet_sampling']['unique_feeders'].values())
        np.savez_compressed(args.output / 'fleet-sampling.npz', **samples)
        del samples
        report['shared_weather_observation']['battery_curves'] = (
            'Independent feeder/rating/curve/placement streams from fleet_seed.')
        del report['physical_variant']['passive_demand_and_pv_ratings_unchanged']
        report['physical_variant']['passive_demand_and_pv'] = (
            'Passive peaks use independently drawn ratings before the control multiplier.')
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
    environment_phase = f'{fleet}_environment'
    report["phase"] = environment_phase
    write_report(path, report)
    built = time.perf_counter()
    build_runtime = build_independent_runtime if fleet == 'independent' else build_repeated_runtime
    with build_runtime(full_config, base.episode_provider, data_split="train") as runtime:
        report["phase_seconds"][environment_phase] = time.perf_counter() - built
        if fleet == 'independent':
            runtime.episode_provider.write_metadata(args.output)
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
        identity, normalization = checkpoint_identity(full_config, runtime,
            entry=main, config_paths=(base_path, full_path),
            source_hashes={"benchmark.entry": report["script_sha256"],
                           **report["support_source_sha256"]})
        first_update = 0
        if args.resume_checkpoint is not None:
            restored = load_checkpoint(args.resume_checkpoint, expected_identity=identity,
                deserialize_learner=lambda payload: learner.restore_state(state, payload))
            iterator.close()
            iterator = runtime.episode_provider.restore_batches(restored.episode_schedule)
            state = jax.block_until_ready(jax.device_put(restored.learner_state, placement))
            first_update = restored.runner.update_count
            previous_path = args.resume_checkpoint.parent.parent / "million.json"
            previous = json.loads(previous_path.read_text())
            report["updates"] = previous["updates"][:first_update]
            assert [row["update"] for row in report["updates"]] == list(range(1, first_update+1))
            report["resume"] = dict(checkpoint=str(args.resume_checkpoint),
                checkpoint_sha256=hashlib.sha256(args.resume_checkpoint.read_bytes()).hexdigest(),
                first_new_update=first_update+1, inherited_updates=first_update,
                previous_report=str(previous_path),
                previous_report_sha256=hashlib.sha256(previous_path.read_bytes()).hexdigest())
            del restored, previous
        report["checkpoint_policy"] = dict(every_fresh_updates=args.checkpoint_every,
            keep=2, publication="Atomic public SAGEflex checkpoint; explicit resume only.",
            state="Complete learner, optimizer, multipliers, RNG, counters and next episode schedule.")
        report["checkpoint_identity"] = identity.to_document()
        report["checkpoint_writes"] = [save_training_checkpoint(args.output,
            learner, state, iterator, identity, normalization,
            episode_length=full_config.steps_per_environment_per_update,
            episode_batch=report["global_episode_batch"])]
        write_report(path, report)
        try:
            if first_update < args.updates:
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
            for index in range(first_update, args.updates):
                received = time.perf_counter()
                if index != first_update:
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
                for diagnostic in ('invalid_environment_gradient_fraction',
                                   'rejected_environment_gradient_fraction'):
                    if gradient_anomalies == 'error':
                        assert named[diagnostic] == 0
                    elif named[diagnostic] > 0:
                        print(f'WARNING: update {index+1}: {diagnostic}='
                              f'{named[diagnostic]:.6g}; learner rejection remains active.', flush=True)
                assert record["cache_size"] == 1
                if (index+1) % args.checkpoint_every == 0 or index+1 == args.updates:
                    report["checkpoint_writes"].append(save_training_checkpoint(args.output,
                        learner, state, iterator, identity, normalization,
                        episode_length=full_config.steps_per_environment_per_update,
                        episode_batch=report["global_episode_batch"]))
                    write_report(path, report)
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
                preview = runtime.episode_provider.restore_batches(iterator.snapshot())
                try:
                    export_batch = next(preview)
                finally:
                    preview.close()
                compiled = owner._compiled_update.lower(state, export_batch.profiles).compile()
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
