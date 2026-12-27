"""Three sites with a shared tariff, one feeder or three coupled feeders."""

from pathlib import Path

import numpy as np
import pandas as pd
import sageflex
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.hems import EnvironmentParameters as HEMSParameters
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.envs.trans_distnet_env import EnvironmentParameters as CoupledParameters
from sageflex.networks.feeder_config import DistributionFeeder


def experiment(environment, constrained=True, *, algorithm=GRADMAP):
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
                pcc_import_limit=800.0,
                pcc_export_limit=600.0,
            )
        )
        penalties["pcc"] = 5000.0 if constrained else 0.0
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
            transmission_current=60000.0 if constrained else 0.0,
        )
    settings = dict(
        data_path="coupling_illustration/train",
        algorithm=algorithm,
        environment=env_class,
        network_name=network,
        seed=42,
        training_episode_order_seed=42,
        evaluation_seed=1001,
        action_type="continuous",
        hours=24,
        dt=1.0,
        num_parallel_envs=500,
        steps_per_environment_per_update=24,
        training_updates=300,
        hidden_dims=(32, 32),
        learning_rate=0.002,
        updates_per_chunk=1,
        checkpoint_interval_chunks=150,
        max_resume_checkpoints=2,
        validation_interval_chunks=50,
        selection_strategy="validation",
        validation_seeds=(101,),
        validation_fraction=1 / 3,
        evaluation_batch_size=3,
        tracking_mode="disabled",
        runs_directory="results/runs",
        run_name=f"{environment}_{'limited' if constrained else 'ignored'}",
        profile_assignments=dict(assignment=assignment, assignment_seed=42),
        agent_configs=agents,
        environment_options=options,
        constraint_penalties=penalties,
    )
    if algorithm is GRADMAP:
        settings.update(
            record_episode_batches=True,
            episode_batch_size=500,
            activation="tanh",
            initial_log_std=-2.0,
            entropy_coefficient=0.001,
            proximal_updates=20,
            initial_proximal_coefficient=1000.0,
        )
    return settings


def prepare(destination=Path("data/coupling_illustration"), *, print_fn=print):
    # Days share a daily template. Held-out days are not a generalization test.
    scales = [0.96, 0.98, 1.0, 0.99, 0.97, 1.0, 0.98, 1.0, 0.96, 0.97, 0.99, 1.0]
    for name, days in (("train", scales[:9]), ("test", scales[9:])):
        folder = destination / name
        folder.mkdir(parents=True)
        hour = np.tile(np.arange(24), len(days))
        day_scale = np.repeat(days, 24)
        demand = (
            0.45
            + 0.25 * np.exp(-(((hour - 8) / 2.5) ** 2))
            + 0.5 * np.exp(-(((hour - 19) / 3.0) ** 2))
        ) * day_scale
        solar = np.maximum(np.sin(np.pi * (hour - 6) / 12), 0) ** 2 * day_scale
        price = np.select(
            [hour < 6, (hour >= 17) & (hour < 21)], [0.08, 0.40], default=0.18
        )
        time = np.arange(len(hour))
        pd.DataFrame({
            "agent_id": "illustration", "time_idx": time,
            "import_price__GBP_per_kWh": price, "export_price__GBP_per_kWh": price * 0.5,
        }).to_csv(folder / "agent.csv", index=False)
        for group, values in (("demand", demand), ("solar", solar)):
            pd.DataFrame({
                "device_id": "illustration", "time_idx": time, f"{group}__unitless": values,
            }).to_csv(folder / f"{group}.csv", index=False)
        for network in ("distribution", "transmission"):
            pd.DataFrame({
                "network_profile_id": "illustration", "time_idx": time, "demand__unitless": demand,
            }).to_csv(folder / f"{network}_demand.csv", index=False)
        sageflex.verify_data(folder, interval_seconds=3600, print_fn=print_fn)
