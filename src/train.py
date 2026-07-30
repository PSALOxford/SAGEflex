#!/usr/bin/env python3
"""
Training runner.

Usage:
    uv run src/train.py --config conf/ippo_hems_smoke_2node.py
e.g.
    uv run src/train.py --config conf/prdl_mappo_het_ieee13.py --data-path path/to/data/
Use `--validation full` to restore the slower row-by-row schema scan, or
`--validation none` to skip timeseries validation entirely.
`--episode-provider grain` skips raw CSV validation and uses the artifact
manifest instead.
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
from sageflex.data.envs.generate_synthetic_6node_csv_data import (
    build_example_6_node_dataset,
)
from sageflex.data.runner_support import build_episode_provider, resolve_validation_mode
from sageflex.data.validation.validator import (
    ValidationReport,
    validate_dataset,
    validate_manifest_schema,
)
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
        "--data-path",
        type=Path,
        required=False,
        default=None,
        help="Path to directory containing training and evaluation data. Overrides any data_path specified in the config file.",
    )
    parser.add_argument(
        "--validation",
        type=str,
        choices=("none", "basic", "full"),
        default="basic",
        help=(
            "Validation mode for the dataset: "
            "'none' skips timeseries validation and only loads the manifest, "
            "'basic' runs the fast vectorized checks, and "
            "'full' adds the slow row-by-row schema scan."
        ),
    )
    parser.add_argument(
        "--episode-provider",
        type=str,
        choices=("inmemory", "grain"),
        default="inmemory",
        help=(
            "Episode provider backend. "
            "'inmemory' reads canonical dataset into RAM; "
            "'grain' reads from artifacts built via src/sageflex/data/build_training_store.py."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        required=False,
        default=None,
        help=(
            "Optional path to artifacts directory for grain provider. "
            "Defaults to <data-path>/artifacts or manifest-declared artifacts path."
        ),
    )
    parser.add_argument(
        "--generate-example-6-node-data",
        action="store_true",
        default=False,
        help=(
            "Generate src/sageflex/data/envs/example_6_nodes_csv if the configured "
            "data path points there and the directory is missing."
        ),
    )
    args = parser.parse_args()
    effective_validation = resolve_validation_mode(
        args.validation, args.episode_provider
    )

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

    # Override data_path in config if specified via command-line argument
    if args.data_path is not None:
        config.data_path = args.data_path
        print(
            f"Overriding config data_path with command-line argument: {config.data_path}"
        )
    if config.data_path is None:
        raise ValueError(
            "Data path must be specified either in the config file or via --data-path argument."
        )
    if isinstance(config.data_path, str):
        config.data_path = Path(config.data_path)
    should_build_example_6 = Path(config.data_path).name == "example_6_nodes_csv" and (
        args.generate_example_6_node_data or not Path(config.data_path).is_dir()
    )
    if should_build_example_6:
        print(f"Generating dataset at {config.data_path}...")
        build_example_6_node_dataset(config.data_path)
    if not Path(config.data_path).is_dir():
        raise NotADirectoryError(
            f"Data path {config.data_path} does not exist or is not a directory."
        )

    num_devices = sum(
        len(agent_cfg.get("devices", [])) for agent_cfg in config.agent_configs
    )
    if args.episode_provider == "grain":
        if args.validation == "none":
            print(
                "Skipping raw CSV validation because --episode-provider grain "
                "uses artifact-backed .npy data. The Grain provider validates "
                "the artifacts manifest instead."
            )
        else:
            print(
                f"Overriding --validation {args.validation!r} to 'none' because "
                "--episode-provider grain uses artifact-backed .npy data. The "
                "Grain provider validates the artifacts manifest instead."
            )
        config.episode_provider = build_episode_provider(
            provider_name="grain",
            data_path=config.data_path,
            episodes_per_batch=config.episodes_per_batch,
            num_devices=num_devices,
            episode_length=None,
            artifacts_dir=args.artifacts_dir,
        )
        manifest = config.episode_provider.manifest
    else:
        # Validate timeseries data before training
        if effective_validation != "none":
            print(
                f"Validating timeseries data at {config.data_path} "
                f"with {effective_validation} validation..."
            )
            val_t0 = time.perf_counter()
            report = validate_dataset(
                config.data_path,
                agent_configs=config.agent_configs,
                full_validate=effective_validation == "full",
            )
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
            print(
                "Skipping timeseries data validation as per --validation none "
                "(not recommended)"
            )
            print("Still validating manifest.json schema...")
            report = ValidationReport()
            manifest_path = config.data_path / "manifest.json"

            if not manifest_path.is_file():
                raise FileNotFoundError(f"Manifest file not found at {manifest_path}")

            with manifest_path.open("r", encoding="utf-8") as f:
                import json

                manifest_dict = json.load(f)

            validate_manifest_schema(report=report, manifest=manifest_dict)

            if report.errors:
                print("Manifest validation failed with errors:")
                for error in report.errors:
                    print(f"  - {error}")
                raise ValueError(
                    "Manifest validation failed. Please fix the errors and try again."
                )
            else:
                print("Manifest validation passed.")

        manifest = report.manifest
        config.episode_provider = build_episode_provider(
            provider_name="inmemory",
            data_path=config.data_path,
            episodes_per_batch=config.episodes_per_batch,
            num_devices=num_devices,
            episode_length=int(manifest["episode_length"]),
        )

    print(f"Using EpisodeProvider: {type(config.episode_provider).__name__}")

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


if __name__ == "__main__":
    main()
