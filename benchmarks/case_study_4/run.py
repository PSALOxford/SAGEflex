"""Run or plot the independent-feeder experiment."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import sageflex
from benchmarks.case_study_4.config import fleet_sample_arrays

PAPER_RECORDS = Path(__file__).parent / "published/isambard-20261128-repeat"
FLEET_RECORD = Path(__file__).parent / "published/training/fleet-sampling.npz"


def plot_paper(output, records=PAPER_RECORDS, fleet=FLEET_RECORD):
    from benchmarks.case_study_4 import (
        topology,
        learning_curves,
        dispatch,
        held_out_metrics,
    )

    output.mkdir(parents=True, exist_ok=True)
    with np.load(records / "paper_data.npz") as arrays:
        metrics = json.loads((records / "paper_metrics.json").read_text())
        learning_curves.plot_learning(arrays, output)
        dispatch.plot_dispatch(arrays, metrics, output)
    failures = {method: 0 for method in ("Naive", "GradMAP")}
    for path in sorted((records / "normalized-test31").glob("day-*/result.json")):
        day = json.loads(path.read_text())
        for method in failures:
            failures[method] += day["methods"][method]["network_failures"]
    held_out_metrics.write_table(metrics["test_scores"], failures, output)
    topology.plot_topology(fleet, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "train", "evaluate", "baseline", "plot"),
        default="all",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Use this Python config instead of the paper settings.")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume this run with the same output directory and config.")
    parser.add_argument("--devices", type=int, nargs="+", default=(0, 1), help="Device IDs for the paper config; a supplied --config sets its own devices.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = ("train", "baseline", "evaluate", "plot") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "plot":
            if args.run is None:
                plot_paper(args.output)
            else:
                from benchmarks.case_study_4.learning_curves import (
                    learning_arrays,
                    plot_learning,
                )
                from benchmarks.case_study_4.dispatch import plot_dispatch
                from benchmarks.case_study_4.topology import plot_topology

                figures = args.output / "figures"
                figures.mkdir(exist_ok=True)
                arrays = learning_arrays(args.run, args.output / "baseline")
                np.savez_compressed(args.output / "training.npz", **arrays)
                plot_learning(arrays, figures)
                with np.load(args.output / "evaluation/paper_data.npz") as dispatch:
                    metrics = json.loads(
                        (args.output / "evaluation/paper_metrics.json").read_text()
                    )
                    plot_dispatch(dispatch, metrics, figures)
                plot_topology(args.output / "fleet-sampling.npz", figures)
        elif stage == "train":
            config_path = args.config or args.output / "config.py"
            if args.resume is None and args.config is None:
                config_path.write_text(
                    "from benchmarks.case_study_4.config import experiment\n"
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
            from benchmarks.case_study_4.held_out_metrics import evaluate_run

            evaluate_run(args.run, args.output / "evaluation")
        else:
            from sageflex.algorithm_tools.artifacts import RunBundle
            from sageflex.evaluation.runs import open_evaluation_runtime
            from benchmarks.case_study_4.learning_curves import measure_paired_training

            bundle = RunBundle.open(args.run)
            with open_evaluation_runtime(bundle) as runtime:
                measure_paired_training(runtime, bundle, args.output / "baseline")
