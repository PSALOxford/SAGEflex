#!/usr/bin/env python3
"""
Training runner.

Usage:
    uv run src/train.py --config conf/mappo_het_ieee13.py
"""

import argparse
import importlib.util
import os
from dataclasses import fields

from sageflex.algorithms.primal_dual_marl import MARLTrainer, TrainingConfig
from sageflex.utils.artifacts import build_artifact_stem, build_run_tag, save_history, save_model
from sageflex.viz.training_curves import plot_training_curves

OUTPUT_DIR = "outputs"


def load_config(config_path: str) -> TrainingConfig:
    spec = importlib.util.spec_from_file_location("cfg", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    config = TrainingConfig()
    field_names = {f.name for f in fields(TrainingConfig)}
    for k, v in mod.config.items():
        if k in field_names:
            setattr(config, k, v)

    if config.agent_configs is None:
        raise ValueError("config.agent_configs must be provided in the config file.")

    config.num_agents = len(config.agent_configs)
    return config


def main():
    parser = argparse.ArgumentParser(description="SAGEflex MARL Training")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to Python config file (e.g. conf/mappo_het_ieee13.py)")
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Using config: {args.config}")
    print(f"Algorithm: {config.algorithm} | Network: {config.network_name} | Agents: {config.num_agents}")

    trainer = MARLTrainer(config)
    params, history = trainer.train()

    run_tag = build_run_tag(config.network_name, config.num_agents, config.constraint_lrs)
    artifact_stem = build_artifact_stem(config.algorithm, config.action_type, run_tag)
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
