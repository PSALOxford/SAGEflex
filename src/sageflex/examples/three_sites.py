"""Three sites with a shared tariff, one feeder or three coupled feeders."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sageflex
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.algorithms.qmix import QMIX
from sageflex.project import project_root
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.envs.trans_distnet_env import EnvironmentParameters as CoupledParameters
from sageflex.networks.feeder_config import DistributionFeeder


def training_case(
    environment, algorithm, *, training_updates=300, num_parallel_envs=500,
    learning_rate=None, split_battery=False, share_parameters=False,
):
    """Return the three-site training settings used in the tutorials and demo."""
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
        penalties["substation"] = 5000.0
    elif environment == "distribution":
        env_class, network = DistNetEnv, "ieee13"
        # Same phase: 632 is upstream; 675 and 680 end different branches from 671.
        for agent, connection in zip(agents, (0, 33, 18)):
            for device in agent["devices"]:
                device["net_index"] = connection
        options = dict(environment_parameters=DistributionParameters(**common_grid))
        assignment["network"] = dict(distribution_demand="shared")
        penalties["voltage"] = 5000.0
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
                # Row 28 is branch 21 to 22. The other branches have higher limits.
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
            transmission_current=60000.0,
        )
    settings = dict(
        data_path="data/three_sites",
        algorithm=algorithm,
        environment=env_class,
        network_name=network,
        seed=48 if environment == "distribution" else 42,
        training_episode_order_seed=10048 if environment == "distribution" else 42,
        evaluation_seed=1001,
        action_type="continuous",
        hours=24,
        dt=1.0,
        num_parallel_envs=num_parallel_envs,
        steps_per_environment_per_update=24,
        training_updates=training_updates,
        hidden_dims=(32, 32),
        learning_rate=0.002,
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
        runs_directory=os.getenv("SAGEFLEX_TUTORIAL_OUTPUT_ROOT", "results/runs"),
        run_name=f"{environment}_{algorithm.name}",
        profile_assignments=dict(assignment=assignment, assignment_seed=42),
        agent_configs=agents,
        environment_options=options,
        constraint_penalties=penalties,
    )
    if algorithm is GRADMAP:
        settings.update(
            record_episode_batches=True,
            episode_batch_size=num_parallel_envs,
            activation="tanh",
            initial_log_std=-2.0,
            entropy_coefficient=0.001,
            proximal_updates=20,
            initial_proximal_coefficient=1000.0,
        )
    elif algorithm is QMIX:
        settings.update(
            action_type="discrete", discrete_action_bins=9,
            learning_rate=0.0003, n_step=8, gradient_steps_per_update=8,
            replay_batch_size=4096, epsilon_anneal_updates=240,
        )
    else:
        settings.update(
            initial_log_std=-2.0, entropy_coefficient=0.001,
            ppo_epochs=4, num_minibatches=1,
        )
    if learning_rate is not None:
        settings["learning_rate"] = learning_rate
    if split_battery:
        devices = agents[2]["devices"]
        battery = devices[0]
        devices[:1] = [
            dict(battery, device_name=name, capacity=600.0, max_power=150.0, end_soc_target=300.0)
            for name in ("west_bank", "east_bank")
        ]
        settings["run_name"] += "_split"
    if share_parameters:
        settings["agent_parameter_groups"] = {"A": "one_battery", "B": "one_battery"}
        settings["run_name"] = f"{environment}_{algorithm.name}_shared"
    if os.getenv("SAGEFLEX_TUTORIAL_MODE") == "ci":
        settings.update(num_parallel_envs=4, training_updates=2, validation_interval_chunks=1)
        if algorithm is GRADMAP:
            settings.update(episode_batch_size=4, proximal_updates=2)
        elif algorithm is QMIX:
            settings.update(learning_starts=32, replay_batch_size=32, replay_capacity=512)
    return settings


def prepare_profiles(destination: Path, *, print_fn=print):
    """Generate and verify twelve synthetic days of hourly prices, demand and solar."""
    # Days share a daily template. Held-out days are not a generalization test.
    answers = iter(("24", "60", "12", "yes", "yes", "1,2", "no", "1,2", "no", "1"))
    sageflex.init_data(destination, input_fn=lambda prompt: next(answers), print_fn=print_fn)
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
    sageflex.verify_data(destination, print_fn=print_fn)


def three_site_dispatch(
    environment, algorithm, *, training_updates=300, num_parallel_envs=500,
    learning_rate=None, split_battery=False, share_parameters=False,
):
    """Prepare the example profiles and return a trainable, replayable configuration.

    Choose HEMS, DistNetEnv or TransDistNetEnv and IPPO, MAPPO, QMIX or GRADMAP.
    The Python source stays available to sweeps, checkpoints and evaluation.
    """
    scenario = {HEMS: "hems", DistNetEnv: "distribution", TransDistNetEnv: "coupled"}[environment]
    root = project_root()
    profiles = root / "data/three_sites"
    if not profiles.exists():
        prepare_profiles(profiles, print_fn=lambda _: None)

    # Give each call its own source so that later notebook edits cannot change a run.
    directory = root / "results/runs/configs"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, suffix=".py",
        prefix=f"{scenario}_{algorithm.name}_", delete=False,
    ) as source:
        source.write(
            f"from sageflex.algorithms.{algorithm.name} import {algorithm.name.upper()}\n"
            "from sageflex.examples.three_sites import training_case\n\n"
            f"config = training_case({scenario!r}, {algorithm.name.upper()},\n"
            f"    training_updates={training_updates!r}, num_parallel_envs={num_parallel_envs!r},\n"
            f"    learning_rate={learning_rate!r}, split_battery={split_battery!r},\n"
            f"    share_parameters={share_parameters!r})\n"
        )
    return sageflex.load_config(source.name)
