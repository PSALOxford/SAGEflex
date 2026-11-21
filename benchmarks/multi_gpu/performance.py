"""Time one learner and the unchanged provider path in a fresh GPU process."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import jax
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np
import sageflex

from benchmarks.multi_gpu.probe import memory, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="*", default=[0, 1])
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--proximal", type=int, default=80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = replace(sageflex.load_config(args.config), num_parallel_envs=args.batch,
        episode_batch_size=args.episodes, proximal_updates=args.proximal,
        training_device_ids=tuple(args.devices) if args.devices else None)
    report = {"phase": "construction", "global_parallel_envs": args.batch,
        "global_episode_batch": args.episodes, "selected_device_ids": config.training_device_ids,
        "steps": config.steps_per_environment_per_update, "proximal_updates": args.proximal,
        "scope": "Single learner process. Update-call timings include implicit placement/transfer; provider-plus-update timing excludes checkpoints/logging.",
        "memory": {}, "updates": []}
    path = args.output / "performance.json"
    write_report(path, report)
    with sageflex.build_experiment(config, purpose="training", config_path=args.config) as runtime:
        learner = runtime.learner
        owner = learner.update.__self__
        report["memory"]["construction"] = memory()
        state = jax.block_until_ready(learner.initialize(jax.random.PRNGKey(config.seed)))
        report["memory"]["initialization_default_device"] = memory()
        if args.devices:
            mesh = Mesh(np.asarray([jax.local_devices()[i] for i in args.devices]),
                ("environments",), axis_types=(AxisType.Auto,))
            placement = NamedSharding(mesh, PartitionSpec())
        else:
            placement = jax.local_devices()[0]
        state = jax.device_put(state, placement)
        jax.block_until_ready(state)
        report["memory"]["initialization_placed"] = memory()
        iterator = runtime.episode_provider.batches(split="train", batch_size=args.episodes,
            seed=config.training_episode_order_seed, shuffle=True, repeat=True)
        try:
            batch = next(iterator)
            report["provider_leaf_placements"] = [
                {"path": jax.tree_util.keystr(name), "shape": leaf.shape,
                 "sharding": str(leaf.sharding), "committed": leaf.committed}
                for name, leaf in jax.tree.leaves_with_path(batch.profiles)]
            report["memory"]["input_from_provider"] = memory()
            started = time.perf_counter()
            warm = jax.block_until_ready(learner.update(state, batch.profiles))
            report["compile_and_discarded_warmup_seconds"] = time.perf_counter() - started
            del warm
            report["memory"]["after_warmup"] = memory()
            for index in range(args.updates):
                started = time.perf_counter()
                if index:
                    batch = next(iterator)
                received = time.perf_counter()
                state, metrics = jax.block_until_ready(learner.update(state, batch.profiles))
                finished = time.perf_counter()
                named = dict(zip(learner.metric_names, np.asarray(metrics.metric_values).tolist(), strict=True))
                report["updates"].append({"update": index + 1,
                    "provider_seconds": received - started,
                    "update_seconds": finished - received,
                    "provider_and_update_seconds": finished - started,
                    "cache_size": owner._compiled_update._cache_size(),
                    "source_block_ids": [m.source_block_id for m in batch.metadata],
                    "metrics": named, "memory": memory()})
                report["phase"] = "updates"
                write_report(path, report)
                assert named["invalid_environment_gradient_fraction"] == 0
                assert named["rejected_environment_gradient_fraction"] == 0
                assert owner._compiled_update._cache_size() == 1
            assert int(state.update_count) == args.updates
            assert int(state.opt_state[1][0].count) == args.updates * args.proximal
            assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(state))
            executable = owner._compiled_update.lower(state, batch.profiles).compile()
            hlo = executable.as_text()
            (args.output / "optimized.hlo.txt").write_text(hlo)
            report["compiled_memory"] = str(executable.memory_analysis())
            report["collective_lines"] = [line.strip() for line in hlo.splitlines()
                if any(op in line for op in ("all-reduce(", "all-gather(", "all-to-all(", "collective-permute("))]
            report["median_update_seconds"] = float(np.median([u["update_seconds"] for u in report["updates"]]))
            report["env_steps_per_second"] = args.episodes * config.steps_per_environment_per_update / report["median_update_seconds"]
            report["phase"] = "complete"
            write_report(path, report)
        finally:
            iterator.close()


if __name__ == "__main__":
    main()
