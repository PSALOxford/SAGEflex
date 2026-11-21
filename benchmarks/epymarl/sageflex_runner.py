"""Shared SAGEflex timing loop for the EPyMARL comparison scripts."""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex import build_experiment


def run_sageflex_learner(
    config: Any,
) -> tuple[dict[str, np.ndarray], float, float, int]:
    """Compile once, then time every configured learner update.

    The returned metric arrays have shape ``(U,)`` and dtype ``float32``,
    where ``U`` is ``learner.total_updates``. Compilation consumes a temporary
    batch, then restores the exact episode schedule used by timed training.
    """
    with build_experiment(config, purpose="training") as runtime:
        learner = runtime.learner
        if learner is None:
            raise RuntimeError("A training runtime must provide a learner.")

        learner_state = learner.initialize(jax.random.PRNGKey(config.seed))
        iterator = runtime.episode_provider.batches(
            split="train",
            batch_size=learner.episode_batch_size or config.num_parallel_envs,
            seed=config.training_episode_order_seed,
            shuffle=True,
            repeat=True,
        )

        snapshot = iterator.snapshot()
        compilation_batch = next(iterator)
        started = time.perf_counter()
        compiled_state, compilation_metrics = learner.update(
            learner_state,
            compilation_batch.profiles,
        )
        jax.device_get((compiled_state, compilation_metrics.metric_values))
        jit_seconds = time.perf_counter() - started
        del compiled_state, compilation_metrics, compilation_batch
        iterator.close()

        iterator = runtime.episode_provider.restore_batches(snapshot)
        metric_rows: list[jax.Array] = []
        started = time.perf_counter()
        try:
            for _ in range(learner.total_updates):
                episode_batch = next(iterator)
                learner_state, training_metrics = learner.update(
                    learner_state,
                    episode_batch.profiles,
                )
                metric_rows.append(
                    training_metrics.metric_values
                )  # float32 (M,)

            # One transfer keeps host synchronization outside the update loop.
            metric_matrix = np.asarray(
                jax.device_get(jnp.stack(metric_rows)),
                dtype=np.float32,
            )  # float32 (U, M)
        finally:
            iterator.close()
        train_seconds = time.perf_counter() - started

        history = {
            name: metric_matrix[:, index]
            for index, name in enumerate(learner.metric_names)
        }
        return (
            history,
            jit_seconds,
            train_seconds,
            len(runtime.environment_metadata.agent_names),
        )
