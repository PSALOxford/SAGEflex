from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements


GROUP_SCHEMAS = {
    "agent": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh",
    },
    "demand": {"demand": "demand__unitless"},
    "solar": {"solar": "solar__unitless"},
    "heat_pump": {"outdoor_temp": "outdoor_temp__degC"},
}
_SIGNAL_OFFSETS = {
    "import_price": 0.0,
    "export_price": 10.0,
    "demand": 20.0,
    "solar": 30.0,
    "outdoor_temp": 40.0,
}


def _write_profile_csv(
    path: Path,
    *,
    id_column: str,
    schema: dict[str, str],
    source_values: dict[str, float],
) -> None:
    rows: list[dict[str, float | int | str]] = []
    for source_id, base_value in source_values.items():
        for time_idx in range(8):
            row: dict[str, float | int | str] = {
                "time_idx": time_idx,
                id_column: source_id,
            }
            for signal_name, column_name in schema.items():
                value = base_value + _SIGNAL_OFFSETS[signal_name] + time_idx
                if signal_name in {"demand", "solar"}:
                    value /= 1000.0
                row[column_name] = value
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_build_episode_provider_returns_compact_grain_provider(
    tmp_path: Path,
) -> None:
    agent_path = tmp_path / "agent.csv"
    demand_path = tmp_path / "demand.csv"
    solar_path = tmp_path / "solar.csv"
    heat_pump_path = tmp_path / "heat_pump.csv"
    _write_profile_csv(
        agent_path,
        id_column="agent_id",
        schema=GROUP_SCHEMAS["agent"],
        source_values={"tariff_z": 200.0, "tariff_a": 100.0},
    )
    _write_profile_csv(
        demand_path,
        id_column="device_id",
        schema=GROUP_SCHEMAS["demand"],
        source_values={"demand_z": 400.0, "demand_a": 300.0},
    )
    _write_profile_csv(
        solar_path,
        id_column="device_id",
        schema=GROUP_SCHEMAS["solar"],
        source_values={"solar_a": 50.0},
    )
    _write_profile_csv(
        heat_pump_path,
        id_column="device_id",
        schema=GROUP_SCHEMAS["heat_pump"],
        source_values={"hp_a": -30.0},
    )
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

    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": "runner-support-test-data",
        "time_axis": {
            "column": "time_idx",
            "step": 1,
            "interval_seconds": 900,
        },
        "groups": {
            group_name: {
                "file": f"{group_name}.csv",
                "id_column": (
                    "agent_id" if group_name == "agent" else "device_id"
                ),
                "signals": schema,
            }
            for group_name, schema in GROUP_SCHEMAS.items()
        },
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    provider = build_episode_provider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_data={
            "path": tmp_path,
            "assignment": {
                "agents": "unique",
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
        episodes_per_batch=1,
        test_prop=0.0,
        validation_prop=0.0,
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
            "tariff_a",
            "tariff_z",
            "demand_a",
            "demand_z",
            "solar_a",
            "solar_a",
            "hp_a",
            "hp_a",
        ]

        batch = next(iter(provider))
        assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
        expected_shapes = {
            ("agent", "import_price"): (1, 2, 4),
            ("agent", "export_price"): (1, 2, 4),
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
        np.testing.assert_allclose(
            np.asarray(batch["demand"]["demand"])[0, 1]
            - np.asarray(batch["demand"]["demand"])[0, 0],
            np.full((4,), 0.1, dtype=np.float32),
        )
    finally:
        provider.close()
