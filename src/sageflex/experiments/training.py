"""Shared training lifecycle for every registered algorithm entry."""

from __future__ import annotations

import os
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import Learner, TrainResult, build_env_metadata
from sageflex.algorithms.catalog import get_algorithm
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.logic import DEFAULT_ENV_LOGIC
from sageflex.envs.registry import make_env
from sageflex.utils.artifacts import (
    build_artifact_stem,
    build_run_tag,
    save_history,
    save_policy_payload,
)
from sageflex.viz.training_curves import plot_training_curves


OUTPUT_DIR = "outputs"


def _train(learner: Learner, provider: Any, seed: int) -> TrainResult:
    """Run the temporary Phase 4 lifecycle around compiled learner chunks."""
    provider.set_split("train")
    episode_iterator = iter(provider)
    learner_state = learner.init(jax.random.PRNGKey(seed))

    print("Warming up JIT compilation...")
    compile_start = time.perf_counter()
    warmup_state, warmup_metrics = learner.learn_chunk(
        learner_state,
        next(episode_iterator),
    )
    jax.block_until_ready((warmup_state, warmup_metrics))
    del warmup_state, warmup_metrics
    print(f"JIT compilation: {time.perf_counter() - compile_start:.2f}s")

    metric_rows: list[jax.Array] = []
    print(f"Starting {learner.num_updates} learner updates:")
    training_start = time.perf_counter()
    try:
        for update_index in range(learner.num_updates):
            learner_state, metrics = learner.learn_chunk(
                learner_state,
                next(episode_iterator),
            )
            metric_rows.append(metrics.values)  # float32 (M,)

            should_print = (
                update_index == 0
                or update_index % learner.print_every == 0
                or update_index == learner.num_updates - 1
            )
            if should_print:
                host_values = np.asarray(jax.device_get(metrics.values))
                values = " | ".join(
                    f"{name}={host_values[index]:.4f}"
                    for index, name in enumerate(learner.metric_names)
                )
                print(
                    f"  Policy after {update_index}/{learner.num_updates} "
                    f"updates | {values}"
                )
    except KeyboardInterrupt:
        print("\nTraining interrupted at the last complete update.")

    jax.block_until_ready(learner_state)
    if metric_rows:
        metric_matrix = np.asarray(
            jax.device_get(jnp.stack(metric_rows))
        )  # float32 (U_completed, M)
    else:
        metric_matrix = np.empty(
            (0, len(learner.metric_names)),
            dtype=np.float32,
        )
    history = {
        name: metric_matrix[:, metric_index]
        for metric_index, name in enumerate(learner.metric_names)
    }
    print(f"Training time (excl. JIT): {time.perf_counter() - training_start:.2f}s")
    return TrainResult(
        learner_state=learner_state,
        history=history,
        policy=learner.make_policy(learner_state),
    )


def run_training(config: Any, *, config_path: str | None = None) -> TrainResult:
    """Train one configured experiment and persist its current artifacts."""
    entry = get_algorithm(config.algorithm)
    config_label = config_path or "<loaded config>"
    print(f"Using config: {config_label}")
    print(
        f"Algorithm: {entry.name} | Env: {config.env_name} | "
        f"Network: {config.network_name} | Agents: {config.num_agents}"
    )

    env_logic = config.env_kwargs.get("env_logic", DEFAULT_ENV_LOGIC)
    provider = build_episode_provider(
        agent_configs=config.agent_configs,
        profile_requirements=build_profile_requirements(
            config.agent_configs,
            env_logic.device_specs,
            env_logic.agent_spec,
        ),
        profile_data=config.profile_data,
        episode_length=config.episode_length,
        episodes_per_batch=config.episodes_per_batch,
        test_prop=config.test_prop,
        validation_prop=config.validation_prop,
        seed=config.seed,
        purpose="training",
        data_storage=config.data_storage,
    )
    config.episode_provider = provider
    try:
        print(provider.assignment_summary)
        print(
            "Episode data: Grain | "
            f"cache={'hit' if provider.profile_cache_hit else 'built'} | "
            f"storage={provider.data_storage} | "
            f"host_compact={provider.compact_bytes / (1024**2):.2f} MiB | "
            f"accelerator_batch={provider.episode_batch_bytes / (1024**2):.2f} MiB"
        )
        print(f"Profile cache: {provider.profile_cache_path}")

        env = make_env(config, mode="train")
        metadata = build_env_metadata(env)
        learner = entry.build(config, env)
        print(f"Episodes Per Batch: {config.episodes_per_batch}")
        print(f"Env Steps Per Update: {learner.episode_steps_per_update}")
        print(f"Num Primal Steps: {learner.num_updates}")
        result = _train(learner, provider, config.seed)
        policy_artifact = learner.export_policy(result.learner_state, metadata)
        labels = entry.artifact_labels(config)

        run_tag = build_run_tag(
            config.env_name,
            config.num_agents,
            dict(labels.constraint_weights),
            artifact_tag=getattr(config, "artifact_tag", None),
        )
        artifact_stem = build_artifact_stem(
            entry.name,
            config.action_type,
            run_tag,
            policy_variant=labels.policy_variant,
        )
        output_dir = os.path.join(OUTPUT_DIR, config.algorithm_dir)
        model_path = save_policy_payload(
            policy_artifact.payload,
            artifact_stem,
            output_dir,
        )
        print(f"Model saved to {model_path}")
        history_path = save_history(
            dict(result.history),
            artifact_stem,
            output_dir,
        )
        print(f"History saved to {history_path}")

        curves_path = os.path.join(
            output_dir,
            "figures",
            f"{artifact_stem}_training_curves.png",
        )
        plot_training_curves(dict(result.history), save_path=curves_path)
        return result
    finally:
        provider.close()
