"""Shared evaluation entry that consumes an algorithm-owned Policy."""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp

from sageflex.algorithms.api import (
    ControllerContext,
    PolicyArtifact,
    build_env_metadata,
)
from sageflex.algorithms.catalog import get_algorithm
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.logic import DEFAULT_ENV_LOGIC
from sageflex.envs.networks.distribution import DistributionBackend
from sageflex.envs.networks.transmission_distribution import (
    TransmissionDistributionBackend,
)
from sageflex.envs.registry import make_env
from sageflex.utils.artifacts import (
    build_artifact_stem,
    build_run_tag,
    load_policy_payload,
)
from sageflex.utils.evaluate_stateful_episodes import run_independent_evaluation
from sageflex.viz.rollout_viz_tools import animate_rollout, run_and_plot_rollout


OUTPUT_DIR = "outputs"


def _feed_forward_action_fn(policy: Any):
    """Adapt a stateless Policy to the current Phase 4 rollout utility."""
    policy_state = policy.initial_state(())
    policy_state = policy.prepare_episode(
        policy_state,
        ControllerContext(
            episode_index=jnp.asarray(0, dtype=jnp.int32),
            source_episode_id=jnp.asarray(0, dtype=jnp.int32),
        ),
    )
    policy_state = policy.reset(
        policy_state,
        jnp.asarray(True, dtype=jnp.bool_),
    )
    if jax.tree.leaves(policy_state):
        raise ValueError(
            "The Phase 4 evaluator accepts feed-forward policies only; "
            "stateful policy carry arrives with the Phase 5 evaluator."
        )

    def action_fn(time_step, env_state, key):
        del env_state
        next_key, policy_key = jax.random.split(key)
        actions, _, _ = policy.act(
            policy_state,
            time_step,
            policy_key,
            deterministic=True,
        )
        return actions, next_key

    return action_fn


def run_evaluation(
    config: Any,
    *,
    config_path: str | None = None,
    model_path: str | None = None,
    data_idx: int = 0,
    force_random_policy: bool = False,
) -> None:
    """Evaluate one loaded policy on independent held-out episodes."""
    entry = get_algorithm(config.algorithm)
    config_label = config_path or "<loaded config>"
    selected_model = "[random init]" if force_random_policy else model_path
    print(f"Config: {config_label}")
    print(f"Model:  {selected_model}")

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
        episodes_per_batch=1,
        test_prop=config.test_prop,
        validation_prop=config.validation_prop,
        seed=config.seed,
        purpose="evaluation",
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
        provider.set_split("test")

        env = make_env(config, mode="test")
        metadata = build_env_metadata(env)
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

        if force_random_policy:
            learner = entry.build(config, env)
            learner_state = learner.init(jax.random.PRNGKey(config.seed))
            policy = learner.make_policy(learner_state)
            eval_artifact_stem = f"random_{artifact_stem}"
            print("Using a randomly initialised policy.")
        else:
            resolved_model_path = model_path or os.path.join(
                output_dir,
                "checkpoints",
                f"{artifact_stem}.msgpack",
            )
            if not os.path.exists(resolved_model_path):
                raise FileNotFoundError(
                    f"Model not found: {resolved_model_path}\n"
                    f"Run `sageflex train {config_label}` first."
                )
            artifact = PolicyArtifact(
                algorithm=entry.name,
                payload=load_policy_payload(resolved_model_path),
                policy_config=entry.policy_config(config),
            )
            policy = entry.load_policy(artifact, metadata)
            eval_artifact_stem = artifact_stem
            print(f"Policy loaded from {resolved_model_path}.")

        action_fn = _feed_forward_action_fn(policy)
        figures_dir = os.path.join(output_dir, "figures")
        results_dir = os.path.join(output_dir, "results")
        os.makedirs(figures_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        print("\nRunning independent held-out evaluation...")
        eval_prefix = os.path.join(
            results_dir,
            f"independent_eval_{eval_artifact_stem}",
        )
        eval_result = run_independent_evaluation(
            env=env,
            action_fn=action_fn,
            key=jax.random.PRNGKey(config.seed + 12345),
            num_days=provider.get_split_episode_count("test"),
            start_day=0,
            save_prefix=eval_prefix,
        )
        summary = eval_result["summary_metrics"]
        global_parts = []
        for global_name in env.global_constraint_names:
            frequency_key = f"{global_name}_step_violation_frequency"
            magnitude_key = f"{global_name}_violation_magnitude"
            if frequency_key in summary and magnitude_key in summary:
                global_parts.append(
                    f"{global_name}Freq: {summary[frequency_key]:.4f} | "
                    f"{global_name}Mag: {summary[magnitude_key]:.4f}"
                )
        if not global_parts:
            global_parts.append("Global constraints: none")
        print(
            "Evaluation summary | "
            + " | ".join(global_parts)
            + " | "
            f"EndFreq: {summary['end_state_violation_frequency']:.4f} | "
            f"EndMag: {summary['end_state_violation_magnitude']:.4f} | "
            f"MeanDailyCost: {summary['mean_daily_cost']:.4f}"
        )

        if env.num_agents <= 10:
            rollout_path = os.path.join(
                figures_dir,
                f"{eval_artifact_stem}_rollout_day{data_idx}.png",
            )
            rollout = run_and_plot_rollout(
                env,
                action_fn,
                key=jax.random.PRNGKey(config.seed),
                data_idx=data_idx,
                save_path=rollout_path,
            )
            backend = env.network_backend
            if isinstance(
                backend,
                (DistributionBackend, TransmissionDistributionBackend),
            ):
                animation_path = os.path.join(
                    figures_dir,
                    f"{eval_artifact_stem}_rollout_day{data_idx}.mp4",
                )
                animate_rollout(
                    env,
                    rollout,
                    data_idx=data_idx,
                    save_path=animation_path,
                )
    finally:
        provider.close()
