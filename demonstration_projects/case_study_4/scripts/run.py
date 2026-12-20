"""Run or plot the independent-feeder experiment."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import sageflex
from conf.config import fleet_sample_arrays

PAPER_RECORDS = ROOT / "results/anchor/isambard-20261216"
FLEET_RECORD = ROOT / "results/anchor/training/fleet-sampling.npz"


def plot_paper(output, records=PAPER_RECORDS, fleet=FLEET_RECORD):
    from scripts import (
        topology,
        learning_curves,
        dispatch,
        held_out_metrics,
    )

    output.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((records / "evaluation/paper_metrics.json").read_text())
    with np.load(records / "training.npz") as arrays:
        learning_curves.plot_learning(arrays, output)
    with np.load(records / "evaluation/paper_data.npz") as arrays:
        dispatch.plot_dispatch(arrays, metrics, output)
    held_out_metrics.write_table(
        metrics["test_scores"], metrics["network_failures"], output
    )
    topology.plot_topology(fleet, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "train", "evaluate", "baseline", "plot"),
        default="all",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Supply a training config. The paper uses conf/config_isambard_gh200x4.py.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path)
    source.add_argument("--anchor", action="store_true", help="Redraw the saved paper measurements with --stage plot.")
    parser.add_argument("--resume", type=Path, help="Resume this run with the same output directory and config.")
    parser.add_argument("--devices", type=int, nargs="+", default=(0, 1), help="Device IDs for the local cuDSS setup. A supplied --config sets its own devices.")
    args = parser.parse_args()
    if args.anchor and args.stage != "plot":
        parser.error("--anchor only applies to --stage plot")
    if args.stage in ("baseline", "evaluate", "plot") and not (args.run or args.anchor):
        parser.error("Supply --run for a new experiment or --stage plot --anchor for the paper figures.")
    args.output = (ROOT / args.output).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = ("train", "baseline", "evaluate", "plot") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "plot":
            if args.anchor:
                plot_paper(args.output)
            else:
                from scripts.learning_curves import learning_arrays

                arrays = learning_arrays(args.run, args.output / "baseline")
                np.savez_compressed(args.output / "training.npz", **arrays)
                plot_paper(args.output / "figures", args.output, args.output / "fleet-sampling.npz")
        elif stage == "train":
            config_path = args.config or args.output / "config.py"
            if args.resume is None and args.config is None:
                config_path.write_text(
                    "from conf.config import experiment\n"
                    f"config = experiment(training_device_ids={tuple(args.devices)!r}, "
                    f"runs_directory={str(args.output/'runs')!r})\n"
                )
            configured = sageflex.load_config(config_path)
            if args.resume is None:
                np.savez_compressed(
                    args.output / "fleet-sampling.npz",
                    **fleet_sample_arrays(configured.agent_configs),
                )
            trained = sageflex.train(
                configured, config_path=config_path,
                resume_from=str(args.resume) if args.resume is not None else None,
            )
            args.run = trained.run_directory
            (args.output / "run.json").write_text(
                json.dumps(dict(run_directory=str(trained.run_directory))) + "\n"
            )
        elif stage == "evaluate":
            from scripts.held_out_metrics import evaluate_run

            evaluate_run(args.run, args.output / "evaluation")
        else:
            from sageflex.algorithm_tools.artifacts import RunBundle
            from sageflex.evaluation.runs import open_evaluation_runtime
            from scripts.learning_curves import measure_paired_training

            bundle = RunBundle.open(args.run)
            with open_evaluation_runtime(bundle) as runtime:
                measure_paired_training(runtime, bundle, args.output / "baseline")
