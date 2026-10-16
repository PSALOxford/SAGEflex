"""Installable command-line interface for SAGEflex experiments."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys
from typing import Any


def _resume_option(argument: str) -> tuple[str, Any]:
    """Parse one explicit FIELD=JSON override without importing the runtime."""
    name, separator, encoded = argument.partition("=")
    if not name or not separator:
        raise argparse.ArgumentTypeError("Use FIELD=JSON, e.g. log_each_update=true.")
    try:
        return name, json.loads(encoded)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(
            f"Resume option {name!r} requires a JSON value: {error.msg}."
        ) from error


def build_parser() -> argparse.ArgumentParser:
    """Build the parser without importing numerical or plotting dependencies."""
    parser = argparse.ArgumentParser(
        prog="sageflex",
        description="Train and evaluate SAGEflex research experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init_data_parser = commands.add_parser(
        "init-data",
        help="Interactively create a reusable profile-data package.",
    )
    init_data_parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional experiment config whose agent/device/network profile "
            "schemas define the menus and templates."
        ),
    )

    verify_data_parser = commands.add_parser(
        "verify-data",
        help="Validate a profile-data package and write its certificate.",
    )
    verify_data_parser.add_argument(
        "path",
        help="Profile-data package directory created by init-data.",
    )
    verify_data_parser.add_argument(
        "--config",
        default=None,
        help="Config defining custom agent, device, or network profile schemas.",
    )

    train_parser = commands.add_parser(
        "train",
        help="Train one experiment from a Python config.",
    )
    train_parser.add_argument("config", help="Path to the Python config file.")
    train_parser.add_argument(
        "--resume",
        default=None,
        help="Existing run directory containing a resumable checkpoint.",
    )
    train_parser.add_argument(
        "--resume-option", action="append", type=_resume_option, default=[],
        metavar="FIELD=JSON",
        help="Operational override with --resume; repeat as needed, e.g. log_each_update=true.",
    )

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Evaluate the selected policy from one run directory.",
    )
    evaluate_parser.add_argument("run_directory", help="Versioned training run directory.")
    evaluate_parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Evaluation seeds; defaults to the seed recorded by the config.",
    )
    evaluate_parser.add_argument(
        "--mode",
        choices=("independent", "chronological_carry"),
        default="independent",
        help="Episode reset/carry protocol.",
    )
    evaluate_parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional positive test-episode limit.",
    )
    evaluate_parser.add_argument(
        "--data-path",
        default=None,
        help=(
            "Dataset directory when the run's recorded machine-local path is "
            "unavailable; content identity is still verified."
        ),
    )
    evaluate_parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample policy actions instead of using deterministic actions.",
    )

    dispatch_parser = commands.add_parser(
        "plot-dispatch",
        help="Plot one episode from the latest test evaluation.",
    )
    dispatch_parser.add_argument("run_directory", help="Versioned training run directory.")
    dispatch_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Evaluated seed to plot; defaults to the report's first seed.",
    )
    dispatch_parser.add_argument(
        "--episode",
        type=int,
        default=0,
        help="Evaluated test episode index; defaults to 0.",
    )
    dispatch_parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path; defaults to a named file inside the run directory.",
    )
    dispatch_parser.add_argument(
        "--agents",
        nargs="+",
        help="Agent names for individual panels; system totals always include all agents.",
    )
    dispatch_parser.add_argument(
        "--data-path",
        default=None,
        help=(
            "Dataset directory when the run's recorded machine-local path is "
            "unavailable; content identity is still verified."
        ),
    )

    sweep_parser = commands.add_parser(
        "sweep",
        help="Run or resume a validation-selected local sweep.",
    )
    sweep_parser.add_argument(
        "spec",
        help="Python file defining one SweepSpec named 'sweep'.",
    )
    sweep_parser.add_argument(
        "--output",
        default=None,
        help="Sweep directory; reuse the same path to resume.",
    )
    sweep_parser.add_argument(
        "--no-final-evaluation",
        action="store_true",
        help="Lock validation selection without opening selected test splits.",
    )

    sync_parser = commands.add_parser(
        "sync",
        help="Synchronize a completed offline tracking mirror.",
    )
    sync_parser.add_argument("path", help="Run or sweep directory.")
    sync_parser.add_argument(
        "--wandb",
        action="store_true",
        required=True,
        help="Synchronize the recorded offline W&B run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse one command and import its numerical implementation lazily."""
    args = build_parser().parse_args(argv)
    if args.command == "init-data":
        from sageflex.tools.data_terminal import DataTerminalUI

        terminal_ui = DataTerminalUI.for_current_terminal()
        if terminal_ui is not None:
            terminal_ui.show_header("Reusable Data Setup", cancellable=True)
        from sageflex.data.setup import DataSetupCancelled, initialise_data_package
        from sageflex.utils.config_loader import load_config

        try:
            config = None if args.config is None else load_config(args.config)
            initialise_data_package(
                config=config,
                terminal_ui=terminal_ui,
            )
        except DataSetupCancelled as exc:
            if terminal_ui is None:
                print(str(exc))
            else:
                terminal_ui.print(str(exc))
        except (FileNotFoundError, FileExistsError, TypeError, ValueError) as exc:
            if terminal_ui is None:
                raise
            terminal_ui.error(str(exc))
            raise SystemExit(2) from None
        return

    if args.command == "verify-data":
        from sageflex.tools.data_terminal import DataTerminalUI

        terminal_ui = DataTerminalUI.for_current_terminal()
        if terminal_ui is not None:
            terminal_ui.show_header("Verify Profile Data", cancellable=False)
        from sageflex.data.verification import verify_data_package
        from sageflex.utils.config_loader import load_config

        try:
            config = None if args.config is None else load_config(args.config)
            verify_data_package(
                args.path,
                config=config,
                terminal_ui=terminal_ui,
            )
        except (FileNotFoundError, TypeError, ValueError) as exc:
            if terminal_ui is None:
                print(f"✗ VERIFICATION FAILED: {exc}", file=sys.stderr)
            else:
                terminal_ui.verification_failed(str(exc))
            raise SystemExit(2) from None
        return

    if args.command == "train":
        from sageflex.utils.config_loader import load_config
        from sageflex.experiments.training import run_training

        config = load_config(args.config)
        run_training(
            config,
            config_path=args.config,
            resume_from=args.resume,
            resume_options=dict(args.resume_option),
        )
        return

    if args.command == "sync":
        from sageflex.experiments.tracking import sync_wandb

        sync_wandb(args.path)
        return

    if args.command == "sweep":
        from sageflex.experiments.sweep_runner import run_sweep_file

        run_sweep_file(
            args.spec,
            output_directory=args.output,
            final_evaluation=not args.no_final_evaluation,
        )
        return

    if args.command == "plot-dispatch":
        from sageflex.experiments.dispatch import plot_dispatch

        plot_dispatch(
            args.run_directory,
            evaluation_seed=args.seed,
            episode_index=args.episode,
            output_path=args.output,
            data_path=args.data_path,
            agents=args.agents,
        )
        return

    from sageflex.experiments.evaluation import run_evaluation

    run_evaluation(
        args.run_directory,
        evaluation_seeds=args.seeds,
        mode=args.mode,
        deterministic=not args.stochastic,
        max_episodes=args.max_episodes,
        data_path=args.data_path,
    )


if __name__ == "__main__":
    main()
