from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sageflex.data.device_data import DEVICE_DATA_SCHEMA
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.runner_support import build_episode_provider


_SIGNAL_OFFSETS = {
    "import_price": 0.0,
    "export_price": 10.0,
    "demand": 20.0,
    "solar": 30.0,
}


def _write_battery_csv(path: Path) -> None:
    rows: list[dict[str, float | int | str]] = []
    for device_id, base_value in {
        "battery_z": 200.0,
        "battery_a": 100.0,
    }.items():
        for time_idx in range(8):
            row: dict[str, float | int | str] = {
                "time_idx": time_idx,
                "device_id": device_id,
            }
            for signal_name, column_name in DEVICE_DATA_SCHEMA[
                "battery"
            ].items():
                row[column_name] = (
                    base_value + _SIGNAL_OFFSETS[signal_name] + time_idx
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_build_episode_provider_returns_compact_grain_provider(
    tmp_path: Path,
) -> None:
    battery_path = tmp_path / "battery.csv"
    _write_battery_csv(battery_path)
    agent_configs = [
        {
            "agent_name": f"home_{index}",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
            ],
        }
        for index in range(2)
    ]

    provider = build_episode_provider(
        agent_configs=agent_configs,
        device_data={
            "battery": {
                "path": battery_path,
                "shared": False,
            }
        },
        episode_length=4,
        episodes_per_batch=1,
        test_prop=0.0,
        validation_prop=0.0,
        seed=7,
        data_storage="memory",
    )
    try:
        assert isinstance(provider, GrainEpisodeProvider)
        assert provider.data_storage == "memory"
        assert [
            assignment["source_device_id"]
            for assignment in provider.device_assignments
        ] == ["battery_a", "battery_z"]

        batch = next(iter(provider))
        assert set(batch) == {"battery"}
        assert set(batch["battery"]) == {
            "import_price",
            "export_price",
            "demand",
            "solar",
        }
        for values in batch["battery"].values():
            assert values.dtype == np.float32
            assert values.shape == (1, 2, 4)

        # Static device/source mappings do not enter the episode batch tree.
        assert set(batch["battery"]).isdisjoint(
            {"device_indices", "source_indices", "source_ids"}
        )
        np.testing.assert_allclose(
            np.asarray(batch["battery"]["demand"])[0, 1]
            - np.asarray(batch["battery"]["demand"])[0, 0],
            np.full((4,), 100.0, dtype=np.float32),
        )
    finally:
        provider.close()
