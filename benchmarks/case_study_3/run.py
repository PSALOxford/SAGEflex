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
from copy import deepcopy
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from sageflex.agents.example_fleets import heterogeneous_grid_agent_configs
from sageflex.algorithms.gradma import GRADMA
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.algorithms.ippo import IPPO
from sageflex.algorithms.mappo import MAPPO
from sageflex.algorithms.qmix import QMIX
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.envs.trans_distnet_env import EnvironmentParameters as CoupledParameters


ENVIRONMENTS = ("hems", "distnet", "coupled")
METHODS = ("ippo", "mappo", "qmix", "gradma", "gradmap")
LEARNING_RATES = (1e-4, 5e-4)
# Rates used for the published 100-environment comparison, in method order.
PAPER_RATES = {
    "hems": dict(ippo=5e-4, mappo=1e-4, qmix=5e-4, gradmap=5e-4),
    "distnet": dict(ippo=5e-4, mappo=5e-4, qmix=5e-4, gradmap=5e-4),
    "coupled": dict(ippo=1e-4, mappo=5e-4, qmix=5e-4, gradmap=5e-4),
}


def mixed_fleet(agents):
    """Repeat the declared heterogeneous homes with independent learner names."""
    templates = heterogeneous_grid_agent_configs()
    fleet = []
    for index in range(agents):
        home = deepcopy(templates[index % len(templates)])
        home["agent_name"] = f"agent_{index}"
        fleet.append(home)
    return fleet


def learning_config(
    *,
    environment,
    method,
    agents,
    batch,
    updates,
    seed,
    learning_rate,
    runs_directory,
    network="ieee123",
    solver=None,
    steps=96,
    data_path="policy_gallery",
    capacity_scale=1.0,
    fleet=None,
    training_device_ids=None,
    validation_fraction=31 / 365,
    test_fraction=31 / 365,
    validation_seeds=(101,),
    checkpoint_environment_step=True,
    distribution_power_flow="implicit_zbus",
    distribution_derivative="implicit",
):
    """Return a normal public config; methods share physics and observations."""
    if solver is None:
        solver = "native_lu" if method in ("ippo", "mappo", "qmix") else "spineax_cudss"
    algorithms = {
        "ippo": IPPO,
        "mappo": MAPPO,
        "qmix": QMIX,
        "gradma": GRADMA,
        "gradmap": GRADMAP,
    }
    environments = {"hems": HEMS, "distnet": DistNetEnv, "coupled": TransDistNetEnv}
    penalties = {
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 50.0,
    }
    if environment == "hems":
        penalties["substation"] = 50.0
        options = {
            "environment_parameters": HEMSParameters(
                capacity_scale=capacity_scale,
                substation_import_limit=4.0 * agents,
                substation_export_limit=4.0 * agents,
            )
        }
        network = "hems"
    else:
        network_options = dict(
            capacity_scale=capacity_scale,
            feeder_base_load_scale=0.2,
            v_min=0.9,
            v_max=1.1,
            distribution_power_flow=distribution_power_flow,
            distribution_derivative=distribution_derivative,
            distribution_linear_solver=solver,
            native_adjoint_tolerance=1e-8,
            native_adjoint_regularization=0.0,
        )
        if environment == "distnet":
            penalties["voltage"] = 50.0
            options = {
                "environment_parameters": DistributionParameters(**network_options)
            }
        else:
            penalties.update(
                distribution_voltage=50.0,
                transmission_voltage=50.0,
                transmission_lineflow=50.0,
            )
            options = {
                "environment_parameters": CoupledParameters(
                    **network_options,
                    transmission_linear_solver=solver,
                    transmission_v_min=1.0178,
                    transmission_v_max=1.07,
                    transmission_line_mva_limit=158.0,
                ),
                "transmission_case": "case14",
                "transmission_max_iterations": 100,
                "transmission_tolerance": 1e-8,
                "transmission_power_scale": 15.0,
            }
        options["network_seed"] = 42
    configuration = dict(
        algorithm=algorithms[method],
        environment=environments[environment],
        network_name=network,
        agent_configs=mixed_fleet(agents) if fleet is None else fleet,
        environment_options=options,
        action_type="discrete" if method == "qmix" else "continuous",
        hidden_dims=(16,),
        seed=seed,
        training_episode_order_seed=4242,
        evaluation_seed=12345,
        training_updates=updates,
        learning_rate=learning_rate,
        max_gradient_norm=0.5,
        num_parallel_envs=batch,
        training_device_ids=training_device_ids,
        hours=steps * 0.25,
        dt=0.25,
        steps_per_environment_per_update=steps,
        data_path=data_path,
        profile_assignments={
            "assignment": {
                "agents": "shared",
                "devices": {
                    "demand": "sample_with_replacement",
                    "solar": "shared",
                    "heat_pump": "shared",
                },
                "network": {
                    "distribution_demand": "shared",
                    "transmission_demand": "shared",
                },
            },
            "assignment_seed": 31415,
        },
        constraint_penalties=penalties,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        validation_seeds=validation_seeds,
        selection_strategy="validation" if validation_fraction else "final",
        updates_per_chunk=min(10, updates),
        validation_interval_chunks=10,
        checkpoint_interval_chunks=10,
        max_resume_checkpoints=1,
        evaluation_batch_size=1,
        tracking_mode="disabled",
        runs_directory=str(runs_directory),
        run_name=f"{environment}_{method}_n{agents}_s{seed}",
    )
    if method == "qmix":
        configuration.update(
            hidden_dims=(64, 64),
            gamma=0.99,
            discrete_action_bins=5,
            replay_capacity=196_608,
            replay_batch_size=8192,
            learning_starts=48_000,
            gradient_steps_per_update=80,
            n_step=8,
            target_update_interval=1,
            epsilon_anneal_updates=300,
            evaluation_epsilon=0.0,
        )
    else:
        configuration.update(
            activation="tanh", initial_log_std=-2.0, entropy_coefficient=0.01
        )
    if method in ("ippo", "mappo"):
        configuration.update(ppo_epochs=80, num_minibatches=1)
    elif method in ("gradma", "gradmap"):
        configuration["checkpoint_environment_step"] = checkpoint_environment_step
        if method == "gradmap":
            configuration["proximal_updates"] = 80
    return configuration


def audit_fleet():
    """Declare three independent controls with a readable interior battery point."""
    controls = [
        dict(
            type="battery",
            capacity=10.0,
            max_power=2.0,
            end_soc_target=5.0,
            use_nonlinear_efficiency=False,
        ),
        dict(
            type="heat_pump",
            p_rated=5.6,
            c_th=2.0,
            r_th=5.0,
            cop=2.25,
            theta_r=20.0,
            end_temp_target=20.0,
            deadband=1.0,
        ),
        dict(type="gen", p_min=0.0, p_max=5.0, ramp_up=0.5, ramp_down=0.5),
    ]
    return [
        dict(
            agent_name=f"agent_{index}",
            devices=[
                dict(control, device_name=control["type"]),
                dict(type="demand", device_name="demand", peak_power_kW=2.0),
                dict(type="solar", device_name="solar", peak_power_kW=1.0),
            ],
        )
        for index, control in enumerate(controls)
    ]


def gradient_config(*, environment, steps, power_flow, derivative, runs_directory):
    """Keep the audit fixture distinct from the actual learning scenario."""
    configuration = learning_config(
        environment=environment,
        method="gradmap",
        agents=3,
        fleet=audit_fleet(),
        batch=1,
        steps=steps,
        updates=1,
        seed=7,
        learning_rate=5e-4,
        runs_directory=runs_directory,
        network="ieee13",
        solver="native_bicgstab" if power_flow == "explicit_zbus" else "sparsax_klu",
        distribution_power_flow=power_flow,
        distribution_derivative=derivative,
    )
    configuration["proximal_updates"] = 1
    if environment != "hems":
        parameters = configuration["environment_options"]["environment_parameters"]
        # These narrow voltage limits activate network sensitivities in an audit
        # fixture; they do not replace the declared learning scenario.
        configuration["environment_options"]["environment_parameters"] = replace(
            parameters, v_min=1.01, v_max=1.011
        )
    return configuration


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
    if args.paper_rates and args.phase != "formal":
        parser.error("--paper-rates requires --phase formal")
    if args.phase == "all":
        for phase in ("tune", "formal", "surrogate"):
            command = [
                sys.executable,
                "-m",
                "benchmarks.case_study_3.run",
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
        from benchmarks.case_study_3.held_out_metrics import check_surrogate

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
                "from benchmarks.case_study_3.run import gradient_config\n"
                f"config = gradient_config(**{options!r})\n"
            )
            check_surrogate(config_path, args.output / environment)
        return
    root = Path(__file__).resolve().parents[2]
    numerical_paths = list((root / "src/sageflex").rglob("*")) + [
        root / "pyproject.toml",
        root / "uv.lock",
        *(
            Path(__file__).with_name(name)
            for name in ("run.py", "learning_curves.py", "held_out_metrics.py")
        ),
    ]
    source_hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in numerical_paths
        if path.is_file() and "__pycache__" not in path.parts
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
            "Published rates from records/formal_raw.csv."
            if args.phase == "formal" and args.paper_rates
            else f"Fixed rate {args.learning_rate}; no new rate search."
            if args.phase == "formal" and args.learning_rate is not None
            else "Maximize selected validation return; choose1e-4 on ties."
        ),
        test_access="None during tuning; each formal run evaluates its saved selected policy on31test days.",
        source_sha256=source_hashes,
        gpu=args.gpu,
        cpu_affinity=args.cpus,
        trials=trials,
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    environment_variables = os.environ | dict(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        PYTHONPATH=os.pathsep.join((".", "src", os.environ.get("PYTHONPATH", ""))),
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
        for relative, expected in source_hashes.items():
            assert (
                hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected
            ), relative
        name = f"{environment}-{method}-s{seed}-lr{rate:g}"
        directory = args.output / name
        command = [
            "taskset",
            "-c",
            args.cpus,
            sys.executable,
            "-m",
            "benchmarks.case_study_3.learning_curves",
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
                cwd=root,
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
        from benchmarks.case_study_3.held_out_metrics import (
            collect_results,
            write_table,
        )
        from benchmarks.case_study_3.learning_curves import validation_curves

        output = args.output / "figures"
        summary = collect_results(args.output, output)
        if "ippo" in args.methods:
            write_table(summary, output)
        validation_curves(
            json.loads((output / "curves.json").read_text()), output, clock=False
        )


if __name__ == "__main__":
    main()
