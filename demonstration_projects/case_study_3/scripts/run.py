"""Run the declared local validation search or matched CS3 training matrix."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.resources import files

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from conf.config import ENVIRONMENTS, LEARNING_RATES, METHODS, PAPER_RATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("all", "tune", "formal", "surrogate"), default="all"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tuning", type=Path)
    parser.add_argument("--paper-rates", action="store_true",
                        help="Run the four paper methods at their published learning rates.")
    parser.add_argument(
        "--learning-rate", type=float,
        help="Use a fixed formal learning rate instead of a tuning selection.",
    )
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--cpus", default="72-79")
    parser.add_argument(
        "--environments", nargs="+", choices=ENVIRONMENTS, default=ENVIRONMENTS
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--agents", type=int, default=96)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--tuning-updates", type=int, default=100)
    args = parser.parse_args()
    if args.output is not None:
        args.output = (ROOT / args.output).resolve()
    if args.paper_rates and args.phase != "formal":
        parser.error("--paper-rates requires --phase formal")
    if args.phase == "all":
        for phase in ("tune", "formal", "surrogate"):
            command = [
                sys.executable,
                "-m",
                "scripts.run",
                "--phase",
                phase,
                "--output",
                str(args.output / phase),
                "--gpu",
                str(args.gpu),
                "--cpus",
                args.cpus,
                "--environments",
                *args.environments,
                "--methods",
                *args.methods,
                "--agents",
                str(args.agents),
                "--batch",
                str(args.batch),
                "--updates",
                str(args.updates),
                "--tuning-updates",
                str(args.tuning_updates),
            ]
            if phase == "formal":
                command.extend(("--tuning", str(args.output / "tune")))
                if args.learning_rate is not None:
                    command.extend(("--learning-rate", str(args.learning_rate)))
            environment = os.environ.copy()
            if phase == "surrogate":
                environment["JAX_PLATFORMS"] = "cpu"
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
        return
    args.output.mkdir(parents=True)
    if args.phase == "surrogate":
        from scripts.held_out_metrics import check_surrogate

        for environment in args.environments:
            config_path = args.output / f"{environment}.py"
            options = dict(
                environment=environment,
                steps=96,
                power_flow="implicit_zbus",
                derivative="implicit",
                runs_directory=str(args.output / "unused"),
            )
            config_path.write_text(
                "from conf.config import gradient_config\n"
                f"config = gradient_config(**{options!r})\n"
            )
            check_surrogate(config_path, args.output / environment)
        return
    package = Path(str(files("sageflex")))
    numerical_paths = list(package.rglob("*")) + [
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
        ROOT / "conf/config.py",
        *(
            Path(__file__).with_name(name)
            for name in ("run.py", "learning_curves.py", "held_out_metrics.py")
        ),
    ]
    file_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in numerical_paths
        if path.is_file() and "__pycache__" not in path.parts
    }
    source_hashes = {
        (Path("sageflex") / p.relative_to(package) if p.is_relative_to(package)
         else p.relative_to(ROOT)).as_posix(): digest
        for p, digest in file_hashes.items()
    }
    if args.phase == "tune":
        trials = [
            (environment, method, 7, rate)
            for environment, method, rate in itertools.product(
                args.environments, args.methods, LEARNING_RATES
            )
        ]
    elif args.paper_rates:
        args.methods = tuple(PAPER_RATES["hems"])
        trials = [
            (environment, method, seed, PAPER_RATES[environment][method])
            for environment, method, seed in itertools.product(
                args.environments, args.methods, (42, 43, 44)
            )
        ]
    elif args.learning_rate is not None:
        trials = [
            (environment, method, seed, args.learning_rate)
            for environment, method, seed in itertools.product(
                args.environments, args.methods, (42, 43, 44)
            )
        ]
    else:
        tuning = json.loads((args.tuning / "selection.json").read_text())
        assert tuning["phase"] == "complete"
        assert tuning["source_sha256"] == source_hashes
        assert tuning["agents"] == args.agents and tuning["batch"] == args.batch
        trials = [
            (environment, method, seed, tuning["learning_rates"][environment][method])
            for environment, method, seed in itertools.product(
                args.environments, args.methods, (42, 43, 44)
            )
        ]
    updates = args.tuning_updates if args.phase == "tune" else args.updates
    manifest = dict(
        phase=args.phase,
        trial_count=len(trials),
        environments=list(args.environments),
        methods=list(args.methods),
        agents=args.agents,
        batch=args.batch,
        steps=96,
        updates=updates,
        training_seeds=[7] if args.phase == "tune" else [42, 43, 44],
        profile_assignment_seed=31415,
        episode_order_seed=4242,
        validation_seeds=[101],
        evaluation_seed=12345,
        validation_days=31,
        test_days=31,
        validation_selection="Maximize mean validation penalized return; retain earlier checkpoint on ties.",
        learning_rate_selection=(
            "PAPER_RATES in conf/config.py, recorded in results/anchor/59fb7be/formal_trials.json."
            if args.phase == "formal" and args.paper_rates
            else f"Fixed rate {args.learning_rate}; no new rate search."
            if args.phase == "formal" and args.learning_rate is not None
            else "Maximize selected validation return and choose 1e-4 on ties."
        ),
        test_access="Each formal run evaluates its selected policy on 31 test days. Tuning uses validation only.",
        source_sha256=source_hashes,
        gpu=args.gpu,
        cpu_affinity=args.cpus,
        trials=trials,
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    environment_variables = os.environ | dict(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        PYTHONPATH=str(ROOT),
        JAX_PLATFORMS="cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        SPARSAX_NUM_THREADS="1",
        XDG_CACHE_HOME=str(args.output.resolve() / "cache"),
    )
    completed = []
    for environment, method, seed, rate in trials:
        # Stop before mixing different numerical source states in one campaign.
        for path, expected in file_hashes.items():
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest() == expected
            ), path
        name = f"{environment}-{method}-s{seed}-lr{rate:g}"
        directory = args.output / name
        command = [
            "taskset",
            "-c",
            args.cpus,
            sys.executable,
            "-m",
            "scripts.learning_curves",
            "--environment",
            environment,
            "--method",
            method,
            "--agents",
            str(args.agents),
            "--batch",
            str(args.batch),
            "--steps",
            "96",
            "--updates",
            str(updates),
            "--seed",
            str(seed),
            "--learning-rate",
            str(rate),
            "--output",
            str(directory),
        ]
        if args.phase == "tune":
            command.append("--training-only")
        start = time.perf_counter()
        with (args.output / (name + ".log")).open("w") as stream:
            subprocess.run(
                command,
                env=environment_variables,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                cwd=ROOT,
            )
        report = json.loads((directory / "result.json").read_text())
        assert report["phase"] == "complete" and report["completed_updates"] == updates
        selection = json.loads(
            (Path(report["run_directory"]) / "selection.json").read_text()
        )
        assert (
            selection["split"] == "validation"
            and selection["metric"] == "episode_return_mean"
        )
        completed.append(
            dict(
                environment=environment,
                method=method,
                seed=seed,
                learning_rate=rate,
                selection=selection,
                directory=str(directory),
                seconds=time.perf_counter() - start,
            )
        )
        (args.output / "completed.json").write_text(
            json.dumps(completed, indent=2) + "\n"
        )
        print(json.dumps(completed[-1]), flush=True)
    if args.phase == "tune":
        rates = {}
        for environment in args.environments:
            rates[environment] = {}
            for method in args.methods:
                candidates = [
                    trial
                    for trial in completed
                    if trial["environment"] == environment and trial["method"] == method
                ]
                best = min(
                    candidates,
                    key=lambda trial: (
                        -trial["selection"]["score"],
                        trial["learning_rate"],
                    ),
                )
                rates[environment][method] = best["learning_rate"]
        (args.output / "selection.json").write_text(
            json.dumps(
                dict(
                    phase="complete",
                    completed_trials=len(completed),
                    learning_rates=rates,
                    agents=args.agents,
                    batch=args.batch,
                    source_sha256=source_hashes,
                ),
                indent=2,
            )
            + "\n"
        )

    else:
        from scripts.held_out_metrics import (
            collect_results,
            write_table,
        )
        from scripts.learning_curves import validation_curves

        output = args.output / "figures"
        summary = collect_results(args.output, output)
        if "ippo" in args.methods:
            write_table(summary, output)
        validation_curves(
            json.loads((output / "curves.json").read_text()), output, clock=False
        )


if __name__ == "__main__":
    main()
