"""Compare learning and update time with equal episode batches and different parallelism.

Outputs contain complete metric curves, first/final learner states, fixed-test
KPIs and runtime provenance. Compilation is timed separately from training.
"""

import argparse
from dataclasses import asdict, replace
import hashlib
from itertools import islice
import json
from pathlib import Path
import time

import jax
import numpy as np

import sageflex
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, resolved_config_document
from sageflex.evaluation.policy import evaluate_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-path", default="test")
    parser.add_argument("--parallel-envs", nargs="+", type=int, default=[10, 5])
    parser.add_argument("--episode-batch-size", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 31])
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--solver", choices=["native_bicgstab", "spineax_cudss"], default="spineax_cudss")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = sageflex.load_config(args.config)
    options = dict(config.environment_options)
    options["environment_parameters"] = replace(
        options["environment_parameters"],
        distribution_power_flow="implicit_zbus" if args.solver == "spineax_cudss" else "explicit_zbus",
        distribution_linear_solver=args.solver,
    )
    config = replace(config, data_path=args.data_path, environment_options=options,
                     num_parallel_envs=args.parallel_envs[0], episode_batch_size=args.episode_batch_size)
    source_root = Path(sageflex.__file__).parent
    report = {
        "runtime": capture_runtime_provenance(),
        "config": resolved_config_document(config),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": {
            str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(source_root.rglob("*.py"))
        },
        "updates": args.updates, "seeds": args.seeds, "runs": [],
    }
    with sageflex.build_experiment(config, purpose="evaluation") as runtime:
        env, provider = runtime.environment, runtime.episode_provider
        report["dataset"] = asdict(provider.dataset_identity)
        test_iterator = provider.batches(
            split="test", batch_size=1, seed=0, shuffle=False, repeat=False,
        )
        held_out = tuple(islice(test_iterator, 3))
        test_iterator.close()
        for parallel in args.parallel_envs:
            learner = config.algorithm.build_learner(replace(config, num_parallel_envs=parallel), env)
            for seed in args.seeds:
                iterator = provider.batches(split="train", batch_size=args.episode_batch_size,
                                            seed=config.training_episode_order_seed, shuffle=True, repeat=True)
                initial = jax.device_put(
                    learner.initialize(jax.random.PRNGKey(seed)), jax.local_devices()[0],
                )
                first_batch = next(iterator)
                started = time.perf_counter()
                first_state, first_metrics = jax.block_until_ready(learner.update(initial, first_batch.profiles))
                compile_seconds = time.perf_counter() - started
                curves = [first_metrics.metric_values]
                state = first_state
                started = time.perf_counter()
                for _ in range(args.updates - 1):
                    state, metrics = learner.update(state, next(iterator).profiles)
                    curves.append(metrics.metric_values)
                jax.block_until_ready((state, curves))
                elapsed = time.perf_counter() - started
                iterator.close()
                evaluation = evaluate_policy(
                    env, learner.build_policy(state), held_out, evaluation_seeds=(1001,),
                    constraint_mode=config.constraint_mode, constraint_penalties=config.constraint_penalties,
                )
                filename = f"{config.algorithm.name}-p{parallel}-e{args.episode_batch_size}-s{seed}.npz"
                np.savez(args.output / filename, metrics=np.asarray(curves),
                         **{f"first_{i}": np.asarray(leaf) for i, leaf in enumerate(jax.tree.leaves(first_state))},
                         **{f"final_{i}": np.asarray(leaf) for i, leaf in enumerate(jax.tree.leaves(state))})
                record = {"parallel_envs": parallel, "episode_batch_size": args.episode_batch_size,
                          "seed": seed, "compile_and_first_update_seconds": compile_seconds,
                          "learner_seconds": elapsed, "timed_updates": args.updates - 1,
                          "metric_names": learner.metric_names, "arrays": filename,
                          "final_metrics": dict(zip(learner.metric_names, np.asarray(curves[-1]).tolist(), strict=True)),
                          "test": asdict(evaluation.aggregate)}
                report["runs"].append(record)
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
