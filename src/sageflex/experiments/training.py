"""Shared training entry used by every command-line surface."""

from __future__ import annotations

import os
from typing import Any

from sageflex.algorithms.ippo import (
    IPPOTrainer,
    TRAINER_NAME as IPPO_TRAINER_NAME,
)
from sageflex.algorithms.primal_dual_marl import (
    MARLTrainer as PrimalDualTrainer,
    TRAINER_NAME as PRIMAL_DUAL_TRAINER_NAME,
    get_active_constraint_weights,
)
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.logic import DEFAULT_ENV_LOGIC
from sageflex.utils.artifacts import (
    build_artifact_stem,
    build_run_tag,
    save_history,
    save_model,
)
from sageflex.viz.training_curves import plot_training_curves


OUTPUT_DIR = "outputs"


def run_training(config: Any, *, config_path: str | None = None) -> None:
    """Train one configured experiment and persist its model and history."""
    config_label = config_path or "<loaded config>"
    print(f"Using config: {config_label}")
    summary = [
        f"Algorithm: {config.algorithm}",
        f"Env: {config.env_name}",
        f"Network: {config.network_name}",
        f"Agents: {config.num_agents}",
    ]
    if hasattr(config, "policy_variant"):
        summary.insert(2, f"Policy: {config.policy_variant}")
    print(" | ".join(summary))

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

        if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
            trainer = PrimalDualTrainer(config)
            constraint_weights = get_active_constraint_weights(config)
            policy_variant = config.policy_variant
        elif config.algorithm == IPPO_TRAINER_NAME:
            trainer = IPPOTrainer(config)
            constraint_weights = dict(
                getattr(config, "constraint_coeffs", {})
            )
            policy_variant = None
        else:
            raise ValueError(
                f"Unsupported algorithm={config.algorithm!r}. Expected one of "
                f"{PRIMAL_DUAL_TRAINER_NAME!r} or {IPPO_TRAINER_NAME!r}."
            )

        params, history = trainer.train()
        run_tag = build_run_tag(
            config.env_name,
            config.num_agents,
            constraint_weights,
            artifact_tag=getattr(config, "artifact_tag", None),
        )
        artifact_stem = build_artifact_stem(
            config.algorithm,
            config.action_type,
            run_tag,
            policy_variant=policy_variant,
        )
        output_dir = os.path.join(OUTPUT_DIR, config.algorithm_dir)

        model_path, _ = save_model(params, artifact_stem, output_dir)
        print(f"Model saved to {model_path}")
        history_path = save_history(history, artifact_stem, output_dir)
        print(f"History saved to {history_path}")

        figures_dir = os.path.join(output_dir, "figures")
        curves_path = os.path.join(
            figures_dir,
            f"{artifact_stem}_training_curves.png",
        )
        plot_training_curves(history, save_path=curves_path)
    finally:
        provider.close()
