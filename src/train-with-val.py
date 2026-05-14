#!/usr/bin/env python3
"""
Training runner.

Usage:
    uv run src/train.py --config conf/prdl_mappo_het_ieee13.py --dataset path/to/dataset
e.g.
    uv run src/train.py --config conf/ippo_hems.py --dataset src/sageflex/data/envs/csv_converted/
"""

import argparse
import os
import time
from pathlib import Path

from sageflex.algorithms.ippo import (
    IPPOTrainer,
    TRAINER_NAME as IPPO_TRAINER_NAME,
)
from sageflex.algorithms.primal_dual_marl import (
    MARLTrainer as PrimalDualTrainer,
    TRAINER_NAME as PRIMAL_DUAL_TRAINER_NAME,
    get_active_constraint_weights,
)
from sageflex.data.validation.validator import validate_dataset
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
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to dataset directory containing training and evaluation data.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        default=False,
        help="Skip dataset validation before training (not recommended)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Using config: {args.config}")
    summary = [
        f"Algorithm: {config.algorithm}",
        f"Network: {config.network_name}",
        f"Agents: {config.num_agents}",
    ]
    if hasattr(config, "policy_variant"):
        summary.insert(2, f"Policy: {config.policy_variant}")
    print(" | ".join(summary))

    # Validate dataset before training
    if not args.no_validate:
        print(f"Validating dataset at {args.dataset}...")
        val_t0 = time.perf_counter()
        report = validate_dataset(args.dataset, agent_configs=config.agent_configs)
        val_secs = time.perf_counter() - val_t0
        if report.ok:
            print(f"Dataset validation passed. ({val_secs:.2f}s)")
            if report.warnings:
                print("Validation warnings:")
                for warning in report.warnings:
                    print(f"  - {warning}")
        else:
            print(f"Dataset validation failed after {val_secs:.2f}s with errors:")
            for error in report.errors:
                print(f"  - {error}")
            raise ValueError(
                "Dataset validation failed. Please fix the errors and try again."
            )
    else:
        print("Skipping dataset validation as per --no-validate flag (not recommended)")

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

    run_tag = build_run_tag(
        config.network_name,
        config.num_agents,
        constraint_weights,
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


if __name__ == "__main__":
    main()
