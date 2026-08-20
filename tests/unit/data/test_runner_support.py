from __future__ import annotations

from pathlib import Path

import numpy as np

from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements


def test_build_episode_provider_returns_compact_grain_provider(
    verified_profile_data: Path,
) -> None:
    agent_configs = [
        {
            "agent_name": f"home_{index}",
            "devices": [
                {"type": "battery", "device_name": "battery"},
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar",
                    "peak_power_kW": 3.0,
                },
                {"type": "heat_pump", "device_name": "heat_pump"},
            ],
        }
        for index in range(2)
    ]

    provider = build_episode_provider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments={
            "path": verified_profile_data,
            "assignment": {
                "agents": "shared",
                "devices": {
                    "demand": "unique",
                    "solar": "shared",
                    "heat_pump": "shared",
                },
                "network": {},
            },
            "assignment_seed": 7,
        },
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=0.0,
        validation_fraction=0.0,
        seed=7,
        purpose="training",
        data_storage="memory",
    )
    try:
        assert isinstance(provider, GrainEpisodeProvider)
        assert provider.data_storage == "memory"
        assert provider.num_agents == 2
        assert provider.num_devices == 8
        assert [
            assignment["source_id"]
            for assignment in provider.data_assignments
        ] == [
            "octopus_agile_2025",
            "octopus_agile_2025",
            "clnr_home_00",
            "clnr_home_01",
            "oxford_pv_2023",
            "oxford_pv_2023",
            "oxford_weather_2023",
            "oxford_weather_2023",
        ]

        batch = next(iter(provider))
        assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
        expected_shapes = {
            ("agent", "import_price"): (1, 1, 4),
            ("agent", "export_price"): (1, 1, 4),
            ("demand", "demand"): (1, 2, 4),
            ("solar", "solar"): (1, 1, 4),
            ("heat_pump", "outdoor_temp"): (1, 1, 4),
        }
        for (group_name, signal_name), expected_shape in expected_shapes.items():
            values = batch[group_name][signal_name]
            assert values.dtype == np.float32
            assert values.shape == expected_shape

        # Static target/source mappings do not enter the episode batch tree.
        assert all(
            "source_indices" not in group_signals
            for group_signals in batch.values()
        )
    finally:
        provider.close()
