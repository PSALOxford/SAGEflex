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
    where ``U`` is ``learner.num_updates``. Compilation consumes a temporary
    batch, then restores the exact scenario schedule used by timed training.
    """
    with build_experiment(config, purpose="training") as runtime:
        learner = runtime.learner
        if learner is None:
            raise RuntimeError("A training runtime must provide a learner.")

        learner_state = learner.init(jax.random.PRNGKey(config.seed))
        iterator = runtime.scenarios.batches(
            split="train",
            batch_size=config.episodes_per_batch,
            seed=config.seed,
            shuffle=True,
            repeat=True,
        )

        snapshot = iterator.snapshot()
        warmup_batch = next(iterator)
        started = time.perf_counter()
        warmup_state, warmup_metrics = learner.learn_chunk(
            learner_state,
            warmup_batch.profiles,
        )
        jax.device_get((warmup_state, warmup_metrics.values))
        jit_seconds = time.perf_counter() - started
        del warmup_state, warmup_metrics, warmup_batch
        iterator.close()

        iterator = runtime.scenarios.restore_batches(snapshot)
        metric_rows: list[jax.Array] = []
        started = time.perf_counter()
        try:
            for _ in range(learner.num_updates):
                batch = next(iterator)
                learner_state, metrics = learner.learn_chunk(
                    learner_state,
                    batch.profiles,
                )
                metric_rows.append(metrics.values)  # float32 (M,)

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
            len(runtime.metadata.agent_names),
        )
