"""Replay zero controls on the exact ordered episode batches of a native run."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from benchmarks.case_study_4.train_naive import naive_training_rollout
from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.algorithm_tools.rollout import episode_gradient_keys
from sageflex.evaluation.runs import verify_run_compatibility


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
        verify_run_compatibility(bundle, runtime)
        provider = runtime.episode_provider
        positions = {source: index for index, source in enumerate(provider.get_split_episode_ids("train"))}
        episode_cost = naive_training_rollout(runtime.environment)

        @jax.jit
        def replay(profiles, reset_keys, step_keys):
            costs, records = jax.lax.map(
                lambda episode: episode_cost(*episode),
                (profiles, reset_keys, jnp.moveaxis(step_keys, 0, 1)),
                batch_size=args.parallel_envs,
            )
            active_steps = jnp.sum(records["active"], axis=1)
            failures = jnp.sum(records["active"] & ~records["converged"], axis=1)
            return jnp.mean(costs, dtype=jnp.float32), costs, active_steps, failures

        with (bundle.path / "naive-training-costs.jsonl").open("w") as output:
            for path in sorted((bundle.path / "episode_batches").glob("*.json")):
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
                mean, costs, active_steps, failures = replay(profiles, reset_keys, step_keys)
                # Partial trajectories cannot be used as full-day cost baselines.
                assert np.all(np.asarray(active_steps) == recorded["episode_length"])
                assert np.all(np.asarray(failures) == 0)
                assert np.isfinite(costs).all()
                output.write(json.dumps(dict(update=recorded["update"], source_block_ids=source_ids,
                                             naive_cost=float(mean), episode_costs=np.asarray(costs).tolist()),
                                        allow_nan=False) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
