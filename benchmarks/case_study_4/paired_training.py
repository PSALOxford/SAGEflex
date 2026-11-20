"""Replay zero controls on a native run's recorded episode batches and PRNG keys."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from benchmarks.case_study_4.train_naive import naive_training_rollout
from sageflex.algorithm_tools.artifacts import RunBundle, read_metrics
from sageflex.algorithm_tools.rollout import episode_gradient_keys
from sageflex.evaluation.runs import verify_run_compatibility


def training_batch_keys(seed, group_count, updates, episode_length, batch):
    """Construct keys for isolated learner probes using the core key rule."""
    rng = jax.random.split(jax.random.PRNGKey(seed), group_count + 1)[0]
    keys = []
    for _ in range(updates):
        rng, reset_keys, step_keys, _ = episode_gradient_keys(rng, batch, episode_length)
        keys.append((rng, reset_keys, step_keys))
    return keys


def batch_naive_rollout(env, *, parallel_envs=1):
    """Match the learner's float32 episode sums and batch mean."""
    rollout = naive_training_rollout(env)

    @jax.jit
    def run(profiles, reset_keys, step_keys):
        costs, records = jax.lax.map(
            lambda episode: rollout(*episode),
            (profiles, reset_keys, jnp.moveaxis(step_keys, 0, 1)), batch_size=parallel_envs,
        )
        return jnp.mean(costs, dtype=jnp.float32), costs, records

    return run


def measure_paired_training(runtime, bundle, output, *, parallel_envs=1):
    """Read recorded IDs and keys, never infer training order from a seed."""
    verify_run_compatibility(bundle, runtime)
    provider = runtime.episode_provider
    positions = {source: index for index, source in enumerate(provider.get_split_episode_ids("train"))}
    # A chunk mean is not the cost of its last individual update.
    train_metrics = {}
    previous_step = 0
    for row in read_metrics(bundle.path / "metrics.jsonl"):
        if row.kind == 'train':
            if row.step - previous_step == 1:
                train_metrics[row.step] = row.metrics
            previous_step = row.step
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    replay = batch_naive_rollout(runtime.environment, parallel_envs=parallel_envs)

    paths = sorted((bundle.path / "episode_batches").glob("*.json"))
    if not paths:
        raise ValueError("Training requires record_episode_batches=True for paired replay.")
    with (output / "updates.jsonl").open("w") as stream:
        for path in paths:
            recorded = json.loads(path.read_text())
            assert recorded["key_rule"] == "episode_gradient_keys-v1"
            assert recorded["dataset_fingerprint"] == bundle.identity.dataset_fingerprint
            source_ids = recorded["source_block_ids"]
            profiles = [provider.get_episode(split="train", index=positions[source]).profiles
                        for source in source_ids]
            profiles = jax.tree.map(lambda *arrays: jnp.stack(arrays), *profiles)
            parent = jax.random.wrap_key_data(jnp.asarray(recorded["key_data"], dtype=jnp.uint32),
                                              impl=recorded["key_impl"])
            _, reset_keys, step_keys, _ = episode_gradient_keys(
                parent, len(source_ids), recorded["episode_length"])
            mean, costs, records = replay(profiles, reset_keys, step_keys)
            active = np.asarray(records['active'])
            # A partial trajectory is not a full-day cost baseline.
            assert np.all(active.sum(axis=1) == recorded["episode_length"])
            assert np.all(~active | np.asarray(records['converged']))
            assert np.isfinite(costs).all()
            row = dict(
                update=recorded["update"], algorithm=bundle.identity.algorithm,
                source_block_ids=source_ids, naive_cost=float(mean),
                episode_costs=np.asarray(costs).tolist(),
                training_episode_completeness="not_established",
            )
            metrics = train_metrics.get(row["update"])
            if metrics is not None:
                row["training_cost"] = metrics["cost"]
                # In these fixed-horizon CS4 environments, zero rejection
                # proves that all physics rollouts completed.
                # Nonzero rejection may also mean a failed derivative, so it
                # cannot establish whether the reported cost covers full days.
                if metrics.get("rejected_environment_gradient_fraction") == 0.0:
                    row["training_episode_completeness"] = "complete"
                    row["cost_difference"] = row["training_cost"] - row["naive_cost"]
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parallel-envs", type=int, default=1)
    args = parser.parse_args()
    bundle = RunBundle.open(args.run)
    config_path = bundle.path / "config.py"
    config = sageflex.load_config(config_path)
    dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
    with sageflex.build_experiment(
        config, purpose="evaluation", config_path=config_path,
        data_path=dataset["local_path"], saved_split_episode_ids=dataset["split_episode_ids"],
    ) as runtime:
        measure_paired_training(runtime, bundle, bundle.path / "paired-naive",
                                parallel_envs=args.parallel_envs)


if __name__ == "__main__":
    main()
