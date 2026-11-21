"""Measure real environment-axis training without changing learner equations."""

import argparse
from dataclasses import replace
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np

import sageflex
from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import verify_data_package


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"phase": report["phase"], "output": str(path)}), flush=True)


def memory():
    return {str(device.id): device.memory_stats() for device in jax.local_devices()}


def initialize_collective(mesh):
    """Create the selected collective before allocating the physical model."""
    partitioned = NamedSharding(mesh, PartitionSpec("environments"))
    ranks = jax.device_put(np.arange(1, mesh.size + 1, dtype=np.float32), partitioned)
    total = jax.jit(jax.shard_map(
        lambda local: jax.lax.psum(local, "environments"), mesh=mesh,
        in_specs=PartitionSpec("environments"), out_specs=PartitionSpec(),
        check_vma=False,
    ))
    started = time.perf_counter()
    observed = jax.block_until_ready(total(ranks))
    seconds = time.perf_counter() - started
    np.testing.assert_array_equal(np.asarray(observed), [mesh.size * (mesh.size + 1) / 2])
    return {"seconds": seconds, "sum": float(np.asarray(observed)[0]), "memory": memory()}


def compare(reference, observed):
    differences = []
    for (path, expected), actual in zip(
        jax.tree.leaves_with_path(reference), jax.tree.leaves(observed), strict=True,
    ):
        expected, actual = np.asarray(expected), np.asarray(actual)
        floating = np.issubdtype(expected.dtype, np.inexact)
        delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        matches = (np.allclose(actual, expected, rtol=8e-5, atol=8e-6)
                   if floating else np.array_equal(actual, expected))
        differences.append({"path": jax.tree_util.keystr(path),
                            "maximum_absolute_difference": float(delta.max()),
                            "matches": bool(matches)})
    return differences


def prepare(args):
    """Use the ordinary initializer and verifier to create a small test package."""
    config_path = args.output / "config.py"
    devices = None if not args.devices else tuple(args.devices)
    config_path.write_text(
        "from dataclasses import replace\n"
        "from conf.distnet.prdl_gradmap_ieee13 import config as base\n"
        "config = dict(base)\n"
        f"config.update(data_path='arc_multigpu_{args.tag}', hours={args.steps / 4!r}, "
        f"dt=0.25, num_parallel_envs={args.batch}, episode_batch_size={args.episodes}, "
        f"steps_per_environment_per_update={args.steps}, proximal_updates={args.proximal}, "
        f"dual_updates={args.updates}, policy_updates_per_dual_update=1, "
        f"training_device_ids={devices!r}, selection_strategy='final', "
        "validation_fraction=0.0, validation_seeds=(), test_fraction=0.25, "
        "updates_per_chunk=1, checkpoint_interval_chunks=1, "
        f"run_name='arc_{args.tag}', tracking_mode='disabled', "
        f"runs_directory={str(args.output / 'runs')!r})\n"
        "options = dict(config['environment_options'])\n"
        "options['environment_parameters'] = replace(options['environment_parameters'], "
        f"distribution_power_flow={'implicit_zbus' if args.solver == 'spineax_cudss' else 'explicit_zbus'!r}, "
        f"distribution_linear_solver={args.solver!r})\n"
        "config['environment_options'] = options\n"
    )
    config = sageflex.load_config(config_path)
    destination = resolve_config_data_path(config.data_path, config_path=str(config_path))
    if not destination.exists():
        answers = iter((str(args.steps // 4), "15", "16", "no", "yes"))
        initialise_data_package(config=config, input_fn=lambda _: next(answers))
    verify_data_package(destination, config=config)
    write_report(args.output / "prepare.json", {
        "phase": "prepared", "config": str(config_path), "data": str(destination),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    })


def chain(args):
    """Keep serial and parallel states independent across all committed updates."""
    config = sageflex.load_config(args.config)
    reference_config = replace(config, training_device_ids=None,
                               num_parallel_envs=args.reference_batch or config.num_parallel_envs)
    mesh = Mesh(np.asarray([jax.local_devices()[i] for i in config.training_device_ids]),
                ("environments",), axis_types=(AxisType.Auto,))
    replicated = NamedSharding(mesh, PartitionSpec())
    partitioned = NamedSharding(mesh, PartitionSpec("environments"))
    report = {"phase": "construction", "devices": [str(d) for d in jax.local_devices()],
              "global_parallel_envs": config.num_parallel_envs,
              "global_episode_batch": config.episode_batch_size,
              "reference_parallel_envs": reference_config.num_parallel_envs,
              "selected_device_ids": list(config.training_device_ids),
              "solver": config.environment_options["environment_parameters"].distribution_linear_solver,
              "steps": config.steps_per_environment_per_update, "proximal_updates": config.proximal_updates,
              "tolerance": {"rtol": 8e-5, "atol": 8e-6}, "updates": [], "memory": {}}
    path = args.output / "chain.json"
    write_report(path, report)
    with sageflex.build_experiment(reference_config, purpose="training",
                                   config_path=args.config) as runtime:
        serial = runtime.learner
        parallel = config.algorithm.build_learner(config, runtime.environment)
        serial_owner = serial.update.__self__
        parallel_owner = parallel.update.__self__
        report["memory"]["construction"] = memory()
        expected = jax.block_until_ready(serial.initialize(jax.random.PRNGKey(config.seed)))
        report["memory"]["initialization_default_device"] = memory()
        expected = jax.device_put(expected, jax.local_devices()[0])
        actual = jax.device_put(jax.device_get(expected), replicated)
        report["memory"]["replicated_initialization"] = memory()
        initial_params = jax.device_get(actual.params)
        iterator = runtime.episode_provider.batches(
            split="train", batch_size=config.episode_batch_size or config.num_parallel_envs,
            seed=config.training_episode_order_seed, shuffle=True, repeat=True,
        )
        try:
            report["phase"] = "updates"
            for index in range(args.updates):
                batch = next(iterator)
                report["memory"][f"input_default_device_{index}"] = memory()
                serial_batch = jax.device_put(batch.profiles, jax.local_devices()[0])
                parallel_batch = jax.device_put(jax.device_get(batch.profiles), partitioned)
                before_cache = parallel_owner._compiled_update._cache_size()
                started = time.perf_counter()
                expected, expected_metrics = jax.block_until_ready(serial.update(expected, serial_batch))
                serial_seconds = time.perf_counter() - started
                started = time.perf_counter()
                actual, actual_metrics = jax.block_until_ready(parallel.update(actual, parallel_batch))
                parallel_seconds = time.perf_counter() - started
                differences = compare((expected, expected_metrics), (actual, actual_metrics))
                metrics = dict(zip(parallel.metric_names, np.asarray(actual_metrics.metric_values).tolist(), strict=True))
                record = {"update": index + 1, "serial_seconds": serial_seconds,
                          "parallel_seconds": parallel_seconds,
                          "cache_before": before_cache,
                          "cache_after": parallel_owner._compiled_update._cache_size(),
                          "source_block_ids": [m.source_block_id for m in batch.metadata],
                          "differences": differences, "metrics": metrics,
                          "state_replicated": all(leaf.sharding.is_fully_replicated
                              and len(leaf.addressable_shards) == len(config.training_device_ids)
                              for leaf in jax.tree.leaves(actual)), "memory": memory()}
                report["updates"].append(record)
                write_report(path, report)
                assert record["cache_after"] == report["updates"][0]["cache_after"], "Update specialization changed after warmup."
                assert all(d["matches"] for d in differences), "Independent training chains differ; inspect per-leaf differences."
                assert record["state_replicated"]
                assert int(actual.update_count) == index + 1
                assert int(actual.opt_state[1][0].count) == (index + 1) * config.proximal_updates
                assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(actual))
                assert metrics["invalid_environment_gradient_fraction"] == 0
                assert metrics["rejected_environment_gradient_fraction"] == 0
        finally:
            iterator.close()
        # Dump optimized code after ordinary update dispatch has established its cache.
        for name, owner, state, profiles in (
            ("serial", serial_owner, expected, serial_batch),
            ("parallel", parallel_owner, actual, parallel_batch),
        ):
            compiled = owner._compiled_update.lower(state, profiles).compile()
            text = compiled.as_text()
            (args.output / f"{name}.hlo.txt").write_text(text)
            report[f"{name}_hlo_collective_lines"] = [line.strip() for line in text.splitlines()
                if any(op in line for op in ("all-reduce(", "all-gather(", "all-to-all(", "collective-permute("))]
            report[f"{name}_compiled_memory"] = str(compiled.memory_analysis())
        report.update(full_state_equivalent=True,
            nonzero_multipliers=bool(np.any(np.asarray(actual.constraint_multipliers) > 0)),
            parameter_change=max(float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                for a, b in zip(jax.tree.leaves(actual.params), jax.tree.leaves(initial_params), strict=True)))
        assert report["parameter_change"] > 0
        assert report["nonzero_multipliers"]
        report["phase"] = "complete"
        write_report(path, report)


def runner(args):
    """Exercise the public entry with its ordinary checkpoint and artifact path."""
    config = sageflex.load_config(args.config)
    started = time.perf_counter()
    with jax.log_compiles(True):
        result = sageflex.train(config)
    metadata = json.loads((Path(result.run_directory) / "metadata.json").read_text())
    assert result.completed_updates == config.dual_updates * config.policy_updates_per_dual_update
    write_report(args.output / "runner.json", {"phase": "complete",
        "completed_updates": result.completed_updates, "run_directory": str(result.run_directory),
        "elapsed_seconds": time.perf_counter() - started, "memory": memory(),
        "metadata_details": metadata["details"]})


def collective(args):
    """Measure replicated-gradient-sized traffic; this is not a training speedup."""
    devices = jax.local_devices()
    mesh = Mesh(np.asarray(devices), ("environments",), axis_types=(AxisType.Auto,))
    sharding = NamedSharding(mesh, PartitionSpec("environments"))
    count = args.gradient_elements
    signal = jax.make_array_from_callback((len(devices), count), sharding,
        lambda index: np.full((1, count), index[0].start + 1, dtype=np.float32))

    def reduce(local_signal):
        def proximal(state, _):
            return jnp.tanh(jax.lax.psum(state, "environments") / len(devices)) + 0.001, None
        return jax.lax.scan(proximal, local_signal, None, length=args.proximal)[0]

    update = jax.jit(jax.shard_map(reduce, mesh=mesh,
        in_specs=PartitionSpec("environments"), out_specs=PartitionSpec("environments"), check_vma=False))
    started = time.perf_counter()
    signal = jax.block_until_ready(update(signal))
    first = time.perf_counter() - started
    seconds = []
    for _ in range(3):
        started = time.perf_counter()
        signal = jax.block_until_ready(update(signal))
        seconds.append(time.perf_counter() - started)
    expected = np.arange(1, len(devices) + 1, dtype=np.float32)
    for _ in range(4 * args.proximal):
        expected[:] = np.tanh(expected.mean()) + np.float32(0.001)
    for shard in signal.addressable_shards:
        np.testing.assert_allclose(np.asarray(shard.data)[0, :8], expected[0], rtol=2e-5, atol=2e-6)
    hlo = update.lower(signal).compile().as_text()
    (args.output / "collective.hlo.txt").write_text(hlo)
    write_report(args.output / "collective.json", {"phase": "complete",
        "scope": "Synthetic dense gradient collective, not the learner or an eight-GPU prediction.",
        "devices": [str(d) for d in devices], "elements_per_device": count,
        "gradient_bytes_per_device": count * 4, "collectives_per_call": args.proximal,
        "compile_and_first_seconds": first, "steady_seconds": seconds,
        "seconds_per_scan_iteration_including_compute": float(np.median(seconds)) / args.proximal,
        "sample_values_match_reference": True,
        "memory": memory()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "chain", "runner", "collective"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="probe")
    parser.add_argument("--solver", default="native_bicgstab", choices=("native_bicgstab", "spineax_cudss"))
    parser.add_argument("--devices", type=int, nargs="*", default=[0, 1])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--reference-batch", type=int)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--proximal", type=int, default=3)
    parser.add_argument("--updates", type=int, default=11)
    parser.add_argument("--gradient-elements", type=int, default=165_240_000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {name: importlib.metadata.version(name) for name in ["jax", "jaxlib", "flax", "optax", "sparsax"]}
    write_report(args.output / "environment.json", {"phase": "environment", "versions": versions,
        "devices": [str(d) + " " + d.device_kind for d in jax.local_devices()],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest() if args.config else None,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    commands = {"prepare": prepare, "chain": chain, "runner": runner, "collective": collective}
    commands[args.mode](args)


if __name__ == "__main__":
    main()
