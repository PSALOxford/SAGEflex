"""Run the three matched environments; settings below define the paper experiment."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import verify_data_package
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.envs.trans_distnet_env import EnvironmentParameters as CoupledParameters
from sageflex.networks.feeder_config import DistributionFeeder


def experiment(environment, constrained=True):
    """Keep assets and data fixed; controls omit only the target grid penalty."""
    agents = [
        dict(
            agent_name=name,
            devices=[
                dict(
                    type="battery",
                    device_name="battery",
                    capacity=1200.0,
                    max_power=300.0,
                    end_soc_target=600.0,
                    net_index=phase,
                ),
                dict(
                    type="demand",
                    device_name="demand",
                    peak_power_kW=160.0,
                    net_index=phase,
                ),
                dict(
                    type="solar",
                    device_name="solar",
                    peak_power_kW=450.0 if environment == "distribution" else 600.0,
                    net_index=phase,
                ),
            ],
        )
        for name, phase in zip(("A", "B", "C"), (33, 34, 35))
    ]
    penalties = dict(soc_step=1000.0, soc_end=1000.0)
    assignment = dict(
        agents="shared", devices=dict(demand="shared", solar="shared"), network={}
    )
    common_grid = dict(
        capacity_scale=1.0,
        v_min=0.95,
        v_max=1.05,
        feeder_base_load_scale=0.2,
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver="native_lu",
        distribution_derivative="implicit",
    )
    if environment == "hems":
        env_class, network = HEMS, "hems"
        options = dict(
            environment_parameters=HEMSParameters(
                capacity_scale=1.0,
                substation_import_limit=800.0,
                substation_export_limit=600.0,
            )
        )
        penalties["substation"] = 5000.0 if constrained else 0.0
    elif environment == "distribution":
        env_class, network = DistNetEnv, "ieee13"
        # Same phase: 632 is upstream; 675 and 680 end different branches from 671.
        for agent, connection in zip(agents, (0, 33, 18)):
            for device in agent["devices"]:
                device["net_index"] = connection
        options = dict(environment_parameters=DistributionParameters(**common_grid))
        assignment["network"] = dict(distribution_demand="shared")
        penalties["voltage"] = 5000.0 if constrained else 0.0
    else:
        env_class, network = TransDistNetEnv, "ieee13"
        options = dict(
            transmission_case="case30",
            distribution_feeders=tuple(
                DistributionFeeder(
                    name=f"feeder_{name}",
                    agents=(name,),
                    transmission_bus=bus,
                    power_scale=50.0,
                )
                for name, bus in zip(("A", "B", "C"), (7, 21, 30))
            ),
            environment_parameters=CoupledParameters(
                **{**common_grid, "v_max": 1.08},
                transmission_linear_solver="native_lu",
                transmission_line_constraint="current",
                # Training-only AC screening: B discharging and C charging both
                # relieve branch 21--22 (row 28); all other ratings remain loose.
                transmission_line_current_limits_A=tuple(
                    98.0 if branch == 28 else 500.0 for branch in range(41)
                ),
            ),
        )
        assignment["network"] = dict(
            distribution_demand="shared", transmission_demand="shared"
        )
        penalties.update(
            distribution_voltage=5000.0,
            transmission_voltage=5000.0,
            transmission_current=60000.0 if constrained else 0.0,
        )
    return dict(
        data_path="coupling_illustration",
        algorithm=GRADMAP,
        environment=env_class,
        network_name=network,
        seed=48 if environment == "distribution" else 42,
        training_episode_order_seed=10048 if environment == "distribution" else 42,
        evaluation_seed=1001,
        action_type="continuous",
        hours=24,
        dt=1.0,
        num_parallel_envs=500,
        episode_batch_size=500,
        steps_per_environment_per_update=24,
        training_updates=300,
        hidden_dims=(32, 32),
        activation="tanh",
        learning_rate=0.002,
        initial_log_std=-2.0,
        entropy_coefficient=0.001,
        proximal_updates=20,
        initial_proximal_coefficient=1000.0,
        record_episode_batches=True,
        updates_per_chunk=1,
        checkpoint_interval_chunks=150,
        max_resume_checkpoints=2,
        validation_interval_chunks=50,
        selection_strategy="validation",
        validation_seeds=(101,),
        validation_fraction=0.25,
        test_fraction=0.25,
        evaluation_batch_size=3,
        tracking_mode="disabled",
        runs_directory="benchmarks/environment_coupling/records",
        run_name=f"{environment}_{'limited' if constrained else 'ignored'}",
        profile_assignments=dict(assignment=assignment, assignment_seed=42),
        agent_configs=agents,
        environment_options=options,
        constraint_penalties=penalties,
    )


def prepare():
    # Days share a daily template. Held-out days are not a generalization test.
    destination = Path("data/coupling_illustration")
    answers = iter(("24", "60", "12", "yes", "yes", "1,2", "no", "1,2", "no", "1"))
    initialise_data_package(destination, input_fn=lambda prompt: next(answers))
    manifest = json.loads((destination / "manifest.json").read_text())
    hour = np.tile(np.arange(24), 12)
    day_scale = np.repeat(
        [0.96, 0.98, 1.0, 0.99, 0.97, 1.0, 0.98, 1.0, 0.96, 0.97, 0.99, 1.0], 24
    )
    demand = (
        0.45
        + 0.25 * np.exp(-(((hour - 8) / 2.5) ** 2))
        + 0.5 * np.exp(-(((hour - 19) / 3.0) ** 2))
    ) * day_scale
    solar = np.maximum(np.sin(np.pi * (hour - 6) / 12), 0) ** 2 * day_scale
    price = np.select(
        [hour < 6, (hour >= 17) & (hour < 21)], [0.08, 0.40], default=0.18
    )
    signals = {
        "agent": {"import_price": price, "export_price": price * 0.5},
        "demand": {"demand": demand},
        "solar": {"solar": solar},
        "distribution_demand": {"demand": demand},
        "transmission_demand": {"demand": demand},
    }
    for name, group in manifest["groups"].items():
        columns = {group["id_column"]: "illustration", "time_idx": np.arange(len(hour))}
        columns.update(
            {
                column: signals[name][signal]
                for signal, column in group["signals"].items()
            }
        )
        pd.DataFrame(columns).to_csv(destination / group["file"], index=False)
    verify_data_package(destination)


def main():
    from benchmarks.environment_coupling.learning import (
        train_experiments,
        plot_learning,
    )
    from benchmarks.environment_coupling.dispatch import (
        evaluate,
        export_measurements,
        plot_dispatch,
        screen,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--environments", nargs="+", choices=("hems", "distribution", "coupled"), default=("hems", "distribution", "coupled"))
    parser.add_argument("--hems-records", type=Path)
    parser.add_argument("--coupled-records", type=Path)
    parser.add_argument(
        "--stage", choices=("all", "screen", "train", "evaluate", "plot"), default="all"
    )
    args = parser.parse_args()
    if args.prepare_data:
        prepare()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "screen"):
        for environment in ("distribution", "coupled"):
            if environment not in args.environments:
                continue
            config_path = args.output / f"{environment}_screen.py"
            config_path.write_text(
                "from benchmarks.environment_coupling.run import experiment\n"
                f"config = experiment({environment!r})\n"
            )
            screen(config_path, args.output / "screen" / environment)
    if args.stage in ("all", "train"):
        train_experiments(args.output, args.environments)
    if args.stage in ("all", "evaluate"):
        for environment in args.environments:
            for mode in ("limited", "ignored"):
                run = Path(
                    json.loads((args.output / f"{environment}_{mode}.json").read_text())[
                        "run_directory"
                    ]
                )
                evaluate(run, run / "traces")
    if args.stage in ("all", "evaluate", "plot"):
        figures = args.output / "figures"
        figures.mkdir(exist_ok=True)
        if args.stage != "plot":
            export_measurements(args.output, figures, args.hems_records, args.coupled_records)
        plot_learning(figures)
        plot_dispatch(figures)


if __name__ == "__main__":
    main()
