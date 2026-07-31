#!/usr/bin/env python3
"""
Training runner.

Usage:
    uv run src/train.py --config conf/ippo_hems_smoke_2node.py
"""

import argparse
import os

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
from sageflex.utils.artifacts import (
    build_artifact_stem,
    build_run_tag,
    save_history,
    save_model,
)
from sageflex.utils.config_loader import load_config
from sageflex.viz.training_curves import plot_training_curves

OUTPUT_DIR = "outputs"


def main():
    parser = argparse.ArgumentParser(description="SAGEflex MARL Training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to Python config file (e.g. conf/prdl_mappo_het_ieee13.py)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Using config: {args.config}")
    summary = [
        f"Algorithm: {config.algorithm}",
        f"Network: {config.network_name}",
        f"Agents: {config.num_agents}",
    ]
    if getattr(config, "env_name", None):
        summary.insert(1, f"Env: {config.env_name}")
    if hasattr(config, "policy_variant"):
        summary.insert(2, f"Policy: {config.policy_variant}")
    print(" | ".join(summary))

    config.episode_provider = build_episode_provider(
        agent_configs=config.agent_configs,
        profile_data=config.profile_data,
        episode_length=config.episode_length,
        episodes_per_batch=config.episodes_per_batch,
        test_prop=config.test_prop,
        validation_prop=config.validation_prop,
        seed=config.seed,
        purpose="training",
        data_storage=config.data_storage,
    )
    print(config.episode_provider.assignment_summary)
    print(
        "Episode data: Grain | "
        f"cache={'hit' if config.episode_provider.profile_cache_hit else 'built'} | "
        f"storage={config.episode_provider.data_storage} | "
        f"host_compact={config.episode_provider.compact_bytes / (1024**2):.2f} MiB | "
        f"accelerator_batch={config.episode_provider.episode_batch_bytes / (1024**2):.2f} MiB"
    )
    print(f"Profile cache: {config.episode_provider.profile_cache_path}")

    # Build trainer
    if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
        trainer = PrimalDualTrainer(config)
        constraint_weights = get_active_constraint_weights(config)
        policy_variant = config.policy_variant
    elif config.algorithm == IPPO_TRAINER_NAME:
        trainer = IPPOTrainer(config)
        constraint_weights = dict(getattr(config, "constraint_coeffs", {}))
        policy_variant = None
    else:
        raise ValueError(
            f"Unsupported algorithm={config.algorithm!r}. "
            f"Expected one of {PRIMAL_DUAL_TRAINER_NAME!r} or {IPPO_TRAINER_NAME!r}."
        )

    # Train!
    params, history = trainer.train()

    artifact_network_name = getattr(config, "env_name", None) or config.network_name
    run_tag = build_run_tag(
        artifact_network_name,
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
    curves_path = os.path.join(figures_dir, f"{artifact_stem}_training_curves.png")
    plot_training_curves(history, save_path=curves_path)
    config.episode_provider.close()


if __name__ == "__main__":
    main()
