"""Installable command-line interface for SAGEflex experiments."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the parser without importing numerical or plotting dependencies."""
    parser = argparse.ArgumentParser(
        prog="sageflex",
        description="Train and evaluate SAGEflex research experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser(
        "train",
        help="Train one experiment from a Python config.",
    )
    train_parser.add_argument("config", help="Path to the Python config file.")

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Evaluate one model on held-out episodes.",
    )
    evaluate_parser.add_argument("config", help="Path to the training config.")
    evaluate_parser.add_argument(
        "--model",
        default=None,
        help="Checkpoint path; defaults to the path derived from the config.",
    )
    evaluate_parser.add_argument(
        "--data-idx",
        type=int,
        default=0,
        help="Held-out episode index used for the rollout plot.",
    )
    evaluate_parser.add_argument(
        "--force-random-policy",
        action="store_true",
        help="Evaluate randomly initialized policy parameters.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse one command and import its numerical implementation lazily."""
    args = build_parser().parse_args(argv)
    from sageflex.utils.config_loader import load_config

    config = load_config(args.config)
    if args.command == "train":
        from sageflex.experiments.training import run_training

        run_training(config, config_path=args.config)
        return

    from sageflex.experiments.evaluation import run_evaluation

    run_evaluation(
        config,
        config_path=args.config,
        model_path=args.model,
        data_idx=args.data_idx,
        force_random_policy=args.force_random_policy,
    )


if __name__ == "__main__":
    main()
