"""Render the first six hours of a seeded IEEE13 rollout."""

import tempfile
from pathlib import Path

import jax

from sageflex.data.assignments import build_profile_requirements
from sageflex.data.providers import GrainEpisodeProvider
import pandas as pd

from sageflex import verify_data
from sageflex.examples import datasets
from sageflex.envs.distnet_env import DistNetEnv, EnvironmentParameters
from sageflex.evaluation.rollouts import collect_rollout
from sageflex.networks.profiles import distribution_profile_requirement
from sageflex.viz_tools import animate_rollout


def home(agent_name, capacity_kWh, max_power_kW):
    return {
        "agent_name": agent_name,
        "devices": [
            {
                "type": "battery",
                "device_name": "battery_main",
                "capacity": capacity_kWh,
                "max_power": max_power_kW,
                "end_soc_target": capacity_kWh / 2,
            },
            {"type": "demand", "device_name": "demand_main", "peak_power_kW": 4.0},
            {"type": "solar", "device_name": "solar_main", "peak_power_kW": 3.0},
        ],
    }


def main(destination="results/distnet-rollout.gif"):
    Path("data").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=Path("data").resolve(), prefix="sageflex-distnet-"
    ) as folder:
        tutorial_agent_configs = [
            home("home_0", capacity_kWh=8.0, max_power_kW=3.5),
            home("home_1", capacity_kWh=9.0, max_power_kW=4.0),
            home("home_2", capacity_kWh=10.0, max_power_kW=4.5),
        ]
        data_root = Path(folder) / "profiles"
        data_root.mkdir()
        for group in ("agent", "solar", "demand"):
            frame = pd.read_csv(datasets.realistic_default() / f"{group}.csv")
            rows = frame[frame.time_idx < 8 * 96]
            rows.to_csv(data_root / f"{group}.csv", index=False)
            if group == "demand":
                network = rows.rename(columns={"device_id": "network_profile_id"})
                network.to_csv(data_root / "distribution_demand.csv", index=False)
        verify_data(data_root, interval_seconds=900, independent_segment_seconds=86400)
        tutorial_profile_assignments = {
            "path": data_root,
            "assignment": {
                "agents": "sample_with_replacement",
                "devices": {
                    "demand": "sample_with_replacement",
                    "solar": "sample_with_replacement",
                },
                "network": {"distribution_demand": "shared"},
            },
            "assignment_seed": 42,
        }

        profile_requirements = (
            *build_profile_requirements(tutorial_agent_configs),
            distribution_profile_requirement("ieee13"),
        )

        with GrainEpisodeProvider(
            agent_configs=tutorial_agent_configs,
            profile_requirements=profile_requirements,
            profile_assignments=tutorial_profile_assignments,
            episode_length=round(24 / 0.25),
            num_parallel_envs=1,
            seed=42,
            data_storage="memory",
        ) as episode_provider:
            env = DistNetEnv(
                agent_configs=tutorial_agent_configs,
                hours=24,
                dt=0.25,
                data_split="train",
                network_seed=42,
                network_name="ieee13",
                environment_parameters=EnvironmentParameters(
                    v_min=0.95,
                    v_max=1.05,
                    feeder_base_load_scale=0.2,
                    distribution_derivative="implicit",
                ),
                action_type="continuous",
                episode_provider=episode_provider,
            )

            def random_action_fn(_time_step, _state, key):
                key, sample_key = jax.random.split(key)
                sample_keys = jax.random.split(sample_key, env.num_agents)
                actions = {
                    agent: env.action_space(agent).sample(sample_keys[i])
                    for i, agent in enumerate(env.agents)
                }
                return actions, key

            rollout = collect_rollout(
                env,
                random_action_fn,
                key=jax.random.PRNGKey(11),
                episode_index=0,
                num_steps=24,  # six hours at 15-minute resolution
                include_grid_telemetry=True,
            )

            animate_rollout(
                env,
                rollout,
                save_path=destination,
                title="Random actions",
                fps=4,
                dpi=100,
                show=False,
            )
            return destination


if __name__ == "__main__":
    print(main())
