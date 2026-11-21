"""Replay complete physical naive batches using the archived B4/E16 training stream."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import sageflex
from sageflex.agents.batching import build_execution_groups
from sageflex.algorithm_tools.artifacts import write_json_document
from sageflex.algorithm_tools.provenance import to_json_value
from benchmarks.case_study_4.paired_training import training_batch_keys
from benchmarks.case_study_4.repeated_profiles import build_repeated_runtime
from benchmarks.case_study_4.train_naive import naive_training_rollout


def accumulated_naive_rollout(env, parallel_envs, episode_batch):
    """Run contiguous physical batches, then take the learner's single E-wide mean."""
    groups = episode_batch // parallel_envs
    rollout = jax.vmap(naive_training_rollout(env), in_axes=(0, 0, 1))
    @jax.jit
    def replay(profiles, reset_keys, step_keys):
        inputs = (
            jax.tree.map(lambda array: array.reshape(groups, parallel_envs, *array.shape[1:]), profiles),
            reset_keys.reshape(groups, parallel_envs, *reset_keys.shape[1:]),
            jnp.moveaxis(step_keys.reshape(env.episode_length, groups, parallel_envs,
                                           *step_keys.shape[2:]), 1, 0),
        )
        _, (costs, records) = jax.lax.scan(
            lambda carry, batch: (carry, rollout(*batch)), None, inputs)
        costs = costs.reshape(episode_batch)
        records = jax.tree.map(lambda array: array.reshape(episode_batch, *array.shape[2:]), records)
        return jnp.mean(costs, dtype=jnp.float32), costs, records
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel-envs", type=int, default=4)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--first-update", type=int, default=1)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.run.resolve()
    recorded = json.loads((source / "million.json").read_text())
    assert recorded["phase"] == "complete" and len(recorded["updates"]) == 400
    config = sageflex.load_config(source / "config.py")
    base_config = sageflex.load_config(source / "base-config.py")
    report = dict(phase="construction", requested_updates=args.updates-args.first_update+1,
        first_update=args.first_update, final_update=args.updates, last_update=args.first_update-1,
        completed_updates=0,
        completed_episodes=0, training_parallel_envs=4, E=16, naive_parallel_envs=args.parallel_envs,
        is_pilot=args.updates != 400, seed=config.seed,
        cost_definition="GradMAP minus naive GBP/day; raw float32 time sum per episode followed by one E16 mean.",
        scope="All1020000agents and full network execute together. Posthoc naive parallelism is recorded separately from training B4; full PF, masks and global E16 keys remain.",
        source_report_sha256=hashlib.sha256((source / "million.json").read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        write_json_document(args.output / "result.json", report)
    save()
    started = time.perf_counter()
    base = sageflex.build_experiment(base_config, purpose="evaluation", config_path=source / "base-config.py")
    with build_repeated_runtime(config, base.episode_provider, data_split="train") as runtime:
        env, provider = runtime.environment, runtime.episode_provider
        assert env.num_agents == env.num_devices == 1020000
        assert config.num_parallel_envs == 4 and config.episode_batch_size == 16
        assert recorded["dataset"]["content_sha256"] == provider.dataset_identity.content_sha256
        with np.load(source / "normalization.npz", allow_pickle=False) as saved:
            current = provider.get_normalization_stats("train")
            assert set(saved.files) == set(current)
            for name in saved.files:
                np.testing.assert_array_equal(current[name], saved[name])
        groups = build_execution_groups(runtime.environment_metadata,
            tuple(None for _ in runtime.environment_metadata.agent_names))
        keys = training_batch_keys(config.seed, len(groups), 400, env.episode_length, 16)
        checkpoint = serialization.msgpack_restore((source / "learner-final.msgpack").read_bytes())
        np.testing.assert_array_equal(np.asarray(keys[-1][0]), checkpoint["rng"])
        del checkpoint
        positions = {int(source_id): index for index, source_id in
                     enumerate(provider.get_split_episode_ids("train"))}
        replay = accumulated_naive_rollout(env, args.parallel_envs, 16)
        report.update(phase="paired_training", construction_seconds=time.perf_counter()-started,
            execution_groups=len(groups), dataset=to_json_value(asdict(provider.dataset_identity)),
            normalization_exactly_matches_training=True, final_training_rng_exactly_matches_checkpoint=True)
        save()
        with (args.output / "updates.jsonl").open("w") as stream:
            for row, (next_rng, reset_keys, step_keys) in zip(
                    recorded["updates"][args.first_update-1:args.updates],
                    keys[args.first_update-1:args.updates], strict=True):
                episodes = [provider.get_episode(split="train", index=positions[source_id])
                            for source_id in row["source_block_ids"]]
                assert [episode.metadata.source_block_id for episode in episodes] == row["source_block_ids"]
                profiles = jax.tree.map(lambda *arrays: jnp.stack(arrays),
                                        *(episode.profiles for episode in episodes))
                if row["update"] == args.first_update:
                    report["phase"] = "compile_and_discarded_warmup"
                    save()
                    warmup_started = time.perf_counter()
                    warmed = jax.block_until_ready(replay(profiles, reset_keys, step_keys))
                    report["compile_and_warmup_seconds"] = time.perf_counter()-warmup_started
                    del warmed
                    report["phase"] = "paired_training"
                    save()
                begin = time.perf_counter()
                mean_cost, costs, records = jax.block_until_ready(replay(profiles, reset_keys, step_keys))
                replay_seconds = time.perf_counter()-begin
                mean_cost, costs, records = jax.device_get((mean_cost, costs, records))
                assert np.asarray(records["active"]).all()
                assert np.asarray(records["converged"]).all()
                assert np.isfinite(costs).all()
                if row["update"] == args.first_update:
                    np.savez_compressed(args.output / "first-batch.npz", costs=costs,
                        step_costs=records["cost"], active=records["active"],
                        converged=records["converged"], source_ids=row["source_block_ids"],
                        reset_keys=np.asarray(reset_keys), step_keys=np.asarray(step_keys))
                    if args.reference is not None:
                        with np.load(args.reference / "first-batch.npz", allow_pickle=False) as reference:
                            for name, observed in (("active", records["active"]), ("converged", records["converged"]),
                                                   ("source_ids", row["source_block_ids"]), ("reset_keys", reset_keys),
                                                   ("step_keys", step_keys)):
                                np.testing.assert_array_equal(np.asarray(observed), reference[name])
                            # Allow reduction-level float32 differences from GPU batching.
                            np.testing.assert_allclose(costs, reference["costs"], rtol=3e-6, atol=.25)
                            np.testing.assert_allclose(records["cost"], reference["step_costs"], rtol=3e-6, atol=.02)
                            comparison = dict(passed=True, reference=str(args.reference),
                                episode_max_absolute_difference=float(np.max(np.abs(costs-reference["costs"]))),
                                step_max_absolute_difference=float(np.max(np.abs(records["cost"]-reference["step_costs"]))),
                                episode_relative_linf_difference=float(np.max(np.abs(costs-reference["costs"]))
                                    / np.maximum(np.max(np.abs(reference["costs"])), np.finfo(np.float32).tiny)),
                                step_relative_linf_difference=float(np.max(np.abs(records["cost"]-reference["step_costs"]))
                                    / np.maximum(np.max(np.abs(reference["step_costs"])), np.finfo(np.float32).tiny)),
                                episode_rtol=3e-6, episode_atol_GBP=.25, step_rtol=3e-6, step_atol_GBP=.02,
                                keys_masks_sources_exact=True,
                                scope="Same first complete16episodes, full PF; batching comparison, not proof of all-row bitwise equality.")
                            write_json_document(args.output / "batch-comparison.json", comparison)
                pair = dict(update=row["update"], source_block_ids=row["source_block_ids"],
                    gradmap_cost=row["metrics"]["cost"], naive_cost=float(mean_cost),
                    cost_difference=row["metrics"]["cost"]-float(mean_cost),
                    per_environment_naive_cost=np.asarray(costs).tolist(),
                    active_steps_per_environment=np.asarray(records["active"]).sum(axis=1).tolist(),
                    retained_next_rng=np.asarray(next_rng).tolist(), reset_keys=np.asarray(reset_keys).tolist(),
                    step_keys_sha256=hashlib.sha256(np.asarray(step_keys).tobytes()).hexdigest(),
                    seconds=replay_seconds)
                stream.write(json.dumps(pair, allow_nan=False)+"\n")
                stream.flush()
                completed = row["update"]-args.first_update+1
                report.update(completed_updates=completed, last_update=row["update"], completed_episodes=16*completed,
                              last_update_seconds=pair["seconds"], elapsed_seconds=time.perf_counter()-started)
                save()
                print(json.dumps(dict(update=row["update"], cost_difference=pair["cost_difference"],
                                      seconds=pair["seconds"])), flush=True)
        report.update(phase="complete", updates_sha256=hashlib.sha256(
            (args.output / "updates.jsonl").read_bytes()).hexdigest())
        save()


if __name__ == "__main__":
    main()
