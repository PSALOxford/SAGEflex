"""Train the declared CS4 methods with native run bundles and held-out evaluation."""

import argparse
import json
from pathlib import Path
import time

import sageflex
from benchmarks.case_study_4.fixed_actions import evaluate_fixed_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agents", type=int, default=1_000_000)
    parser.add_argument("--feeders", type=int, default=120)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", nargs="+", choices=("gradmap", "ippo", "fixed"),
                        default=("gradmap", "ippo", "fixed"))
    parser.add_argument("--solver", default="spineax_cudss")
    parser.add_argument("--network-name", help="Smaller physical network for an execution check.")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--training-device-ids", nargs="+", type=int, default=list(range(8)))
    execution.add_argument("--single-device", action="store_true")
    parser.add_argument("--pilot", action="store_true",
                        help="Three updates and one test day; not a learning-quality result.")
    args = parser.parse_args()
    started = time.perf_counter()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    options = {name: getattr(args, name) for name in
               ("data_path", "agents", "feeders", "batch", "seed", "solver", "network_name")}
    options["training_device_ids"] = None if args.single_device else tuple(args.training_device_ids)
    workflow = dict(phase="training", methods=args.methods, options=options,
                    is_pilot=args.pilot, runs={})
    workflow_path = output / "workflow.json"
    workflow_path.write_text(json.dumps(workflow, indent=2) + "\n")
    for method in args.methods:
        directory = output / method
        directory.mkdir()
        factory = "ippo" if method == "ippo" else "gradmap"
        config_path = directory / "config.py"
        settings = options | dict(runs_directory=str(directory / "runs"))
        source = (f"from benchmarks.case_study_4.{factory}_configuration import {factory}_config\n"
                  f"config = {factory}_config(**{settings!r})\n")
        if args.pilot:
            source += "config.update(dual_updates=1, policy_updates_per_dual_update=3)\n"
        config_path.write_text(source)
        config = sageflex.load_config(config_path)
        if method == "fixed":
            with sageflex.build_experiment(config, purpose="evaluation", config_path=config_path) as runtime:
                evaluate_fixed_actions(config, runtime, directory, pilot=args.pilot)
        else:
            training = sageflex.train(config, config_path=str(config_path))
            workflow["runs"][method] = str(Path(training.run_directory).relative_to(output))
            sageflex.evaluate(training.run_directory, nominal_reset=True,
                              max_episodes=1 if args.pilot else None)
        workflow_path.write_text(json.dumps(workflow, indent=2) + "\n")
    workflow.update(phase="complete", total_seconds=time.perf_counter() - started)
    workflow_path.write_text(json.dumps(workflow, indent=2) + "\n")


if __name__ == "__main__":
    main()
