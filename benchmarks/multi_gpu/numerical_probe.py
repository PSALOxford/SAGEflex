"""Measure numerical differences without changing the strict equivalence gate.

This diagnostic reports disagreements. Completion means that the requested
updates executed, not that two execution layouts passed an equality test.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import jax
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np
import sageflex
from sageflex.algorithm_tools.provenance import capture_runtime_provenance

from benchmarks.multi_gpu.probe import write_report


def differences(reference, observed):
    rows = []
    for (path, expected), actual in zip(jax.tree.leaves_with_path(reference),
                                        jax.tree.leaves(observed), strict=True):
        expected, actual = np.asarray(expected), np.asarray(actual)
        delta = actual.astype(np.float64) - expected.astype(np.float64)
        outside = (np.abs(delta) > (8e-6 + 8e-5 * np.abs(expected))
                   if np.issubdtype(expected.dtype, np.inexact) else actual != expected)
        rows.append({"path": jax.tree_util.keystr(path), "shape": expected.shape,
                     "elements": expected.size, "outside_strict_tolerance": int(outside.sum()),
                     "maximum_absolute_difference": float(np.max(np.abs(delta))),
                     "rms_absolute_difference": float(np.sqrt(np.mean(delta ** 2))),
                     "reference_l2": float(np.linalg.norm(expected.reshape(-1).astype(np.float64))),
                     "difference_l2": float(np.linalg.norm(delta.reshape(-1))),
                     "maximum_reference_absolute_value": float(np.max(np.abs(expected)))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--proximal", type=int, nargs="+", default=[1, 3, 80])
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = sageflex.load_config(args.config)
    devices = [jax.local_devices()[i] for i in config.training_device_ids]
    mesh = Mesh(np.asarray(devices), ("environments",), axis_types=(AxisType.Auto,))
    replicated = NamedSharding(mesh, PartitionSpec())
    partitioned = NamedSharding(mesh, PartitionSpec("environments"))
    report = {"phase": "construction", "scope": __doc__, "runs": [],
              "strict_tolerance": {"atol": 8e-6, "rtol": 8e-5},
              "runtime": capture_runtime_provenance(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "configuration_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
              "devices": [d.device_kind for d in devices]}
    output = args.output / "numerical.json"
    write_report(output, report)
    with sageflex.build_experiment(replace(config, training_device_ids=None),
        purpose="evaluation", config_path=args.config) as runtime:
        iterator = runtime.episode_provider.batches(split="train",
            batch_size=config.episode_batch_size or config.num_parallel_envs,
            seed=config.training_episode_order_seed, shuffle=True, repeat=True)
        try:
            batches = [next(iterator) for _ in range(args.updates)]
        finally:
            iterator.close()
        host_batches = [jax.device_get(batch.profiles) for batch in batches]
        serial_batches = [jax.device_put(batch, jax.local_devices()[0]) for batch in host_batches]
        parallel_batches = [jax.device_put(batch, partitioned) for batch in host_batches]
        for proximal in args.proximal:
            serial = config.algorithm.build_learner(
                replace(config, training_device_ids=None, proximal_updates=proximal), runtime.environment)
            parallel = config.algorithm.build_learner(
                replace(config, proximal_updates=proximal), runtime.environment)
            common = jax.device_get(serial.initialize(jax.random.PRNGKey(config.seed)))
            expected = jax.device_put(common, jax.local_devices()[0])
            actual = jax.device_put(common, replicated)
            record = {"proximal_updates": proximal, "updates": []}
            report["runs"].append(record)
            for index, (serial_batch, parallel_batch) in enumerate(zip(serial_batches, parallel_batches, strict=True)):
                input_reference = expected
                started = time.perf_counter()
                expected, expected_metrics = jax.block_until_ready(serial.update(expected, serial_batch))
                serial_seconds = time.perf_counter() - started
                repeated, repeated_metrics = jax.block_until_ready(serial.update(input_reference, serial_batch))
                started = time.perf_counter()
                actual, actual_metrics = jax.block_until_ready(parallel.update(actual, parallel_batch))
                parallel_seconds = time.perf_counter() - started
                expected_host, actual_host, repeated_host = jax.device_get((expected, actual, repeated))
                for saved in [expected_host, actual_host, repeated_host,
                              expected_metrics, actual_metrics, repeated_metrics]:
                    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(saved))
                rows = differences(expected_host, actual_host)
                repeat_rows = differences(expected_host, repeated_host)
                metric_rows = differences(expected_metrics, actual_metrics)
                repeat_metric_rows = differences(expected_metrics, repeated_metrics)
                expected_named = dict(zip(serial.metric_names, np.asarray(expected_metrics.metric_values).tolist(), strict=True))
                actual_named = dict(zip(parallel.metric_names, np.asarray(actual_metrics.metric_values).tolist(), strict=True))
                names = [jax.tree_util.keystr(p) for p, _ in jax.tree.leaves_with_path(expected_host)]
                arrays = {}
                for prefix, state in [("serial", expected_host), ("parallel", actual_host),
                                      ("repeat", repeated_host), ("initial", common)]:
                    arrays.update({f"{prefix}_{i}": np.asarray(a) for i, a in enumerate(jax.tree.leaves(state))})
                filename = f"k{proximal}-update{index + 1}.npz"
                np.savez_compressed(args.output / filename, **arrays)
                record["updates"].append({"update": index + 1, "differences": rows,
                    "metric_differences": metric_rows,
                    "serial_repeat_differences": repeat_rows,
                    "serial_repeat_metric_differences": repeat_metric_rows, "leaf_paths": names,
                    "arrays": filename, "serial_metrics": expected_named, "parallel_metrics": actual_named,
                    "serial_seconds": serial_seconds, "parallel_seconds": parallel_seconds,
                    "source_block_ids": [m.source_block_id for m in batches[index].metadata],
                    "within_original_strict_tolerance": all(
                        r["outside_strict_tolerance"] == 0 for r in [*rows, *metric_rows])})
                report["phase"] = "updates"
                write_report(output, report)
                np.testing.assert_array_equal(actual_host.rng, expected_host.rng)
                assert int(actual.update_count) == index + 1
                assert int(actual.opt_state[1][0].count) == (index + 1) * proximal
                assert all(np.isfinite(a).all() for a in jax.tree.leaves(actual_host))
                for named in [expected_named, actual_named]:
                    assert named["invalid_environment_gradient_fraction"] == 0
                    assert named["rejected_environment_gradient_fraction"] == 0
            jax.clear_caches()
        report["phase"] = "complete"
        report["all_updates_within_original_strict_tolerance"] = all(
            update["within_original_strict_tolerance"] for run in report["runs"] for update in run["updates"])
        write_report(output, report)


if __name__ == "__main__":
    main()
