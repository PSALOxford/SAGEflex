from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "example_6_nodes_csv"

# Keep raw source cadence in CSV; preprocessing in validator upsamples to this target.
TARGET_EPISODE_LENGTH = 96
DEFAULT_CONTRACT_VARIANT = "hems-block-signals"

CSV_DEVICE_IDS: list[str] = [
    "home_0_battery_main",
    "home_0_heat_pump_main",
    "home_1_battery_main",
    "home_1_heat_pump_main",
    "home_2_battery_main",
    "home_2_heat_pump_main",
]

AGENT_CONFIGS: list[dict[str, Any]] = [
    {
        "agent_name": "home_0",
        "devices": [
            {
                "type": "battery",
                "device_name": "battery_main",
                "capacity": 8.0,
                "max_power": 3.5,
                "end_soc_target": 4.0,
                "solar_scaler": 0.8,
            },
            {
                "type": "heat_pump",
                "device_name": "heat_pump_main",
                "p_rated": 3.8,
                "p_rated_ref": 3.8,
                "c_th": 2.0,
                "r_th": 5.0,
                "cop": 2.25,
                "theta_r": 20.0,
                "end_temp_target": 20.0,
                "deadband": 1.0,
                "temp_t_penalty_coeff": 1.0,
                "temp_end_penalty_coeff": 2.0,
            },
        ],
    },
    {
        "agent_name": "home_1",
        "devices": [
            {
                "type": "battery",
                "device_name": "battery_main",
                "capacity": 9.0,
                "max_power": 4.0,
                "end_soc_target": 4.5,
                "solar_scaler": 1.0,
            },
            {
                "type": "heat_pump",
                "device_name": "heat_pump_main",
                "p_rated": 4.0,
                "p_rated_ref": 4.0,
                "c_th": 2.1,
                "r_th": 5.2,
                "cop": 2.2,
                "theta_r": 20.0,
                "end_temp_target": 20.0,
                "deadband": 1.0,
                "temp_t_penalty_coeff": 1.0,
                "temp_end_penalty_coeff": 2.0,
            },
        ],
    },
    {
        "agent_name": "home_2",
        "devices": [
            {
                "type": "battery",
                "device_name": "battery_main",
                "capacity": 7.5,
                "max_power": 3.2,
                "end_soc_target": 3.75,
                "solar_scaler": 1.1,
            },
            {
                "type": "heat_pump",
                "device_name": "heat_pump_main",
                "p_rated": 3.6,
                "p_rated_ref": 3.6,
                "c_th": 1.9,
                "r_th": 4.8,
                "cop": 2.3,
                "theta_r": 19.5,
                "end_temp_target": 19.5,
                "deadband": 1.0,
                "temp_t_penalty_coeff": 1.0,
                "temp_end_penalty_coeff": 2.0,
            },
        ],
    },
]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _clear_previous_outputs(outdir: Path) -> None:
    for name in (
        "import_price.csv",
        "export_price.csv",
        "demand.csv",
        "solar.csv",
        "temperature.csv",
        "manifest.json",
        "agent_config.py",
        "README.md",
    ):
        target = outdir / name
        if target.exists():
            target.unlink()

    for stale in outdir.glob("*__wide.csv"):
        stale.unlink()
    for stale in outdir.glob("*__long.csv"):
        stale.unlink()


def _load_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    agile = np.load(ROOT / "processed_reshaped_agile_data.npy")  # [2, day, 48]
    pv = np.load(ROOT / "processed_reshaped_pv_data.npy")  # [day, 24]
    temp = np.load(ROOT / "processed_reshaped_temp_data.npy")  # [day, 24]
    wind = np.load(ROOT / "processed_reshaped_wind_data.npy")  # [day, 24]
    return agile, pv, temp, wind


def _days_available(
    agile: np.ndarray, pv: np.ndarray, temp: np.ndarray, wind: np.ndarray
) -> int:
    day_counts = [
        int(agile.shape[1]),
        int(pv.shape[0]),
        int(temp.shape[0]),
        int(wind.shape[0]),
    ]
    days = min(day_counts)
    if days < 1:
        raise ValueError("No overlapping days across source arrays.")
    return days


def _per_device_df(
    values: np.ndarray, column: str, device_names: list[str], steps_per_day: int
) -> pd.DataFrame:
    # values shape: [day, step]
    days, steps = values.shape
    if steps != steps_per_day:
        raise ValueError(
            f"Expected {steps_per_day} steps/day for [{column}] but found {steps}."
        )

    total_rows = days * steps
    time_idx = np.arange(total_rows, dtype=int)

    frames = []
    for device_name in device_names:
        frames.append(
            pd.DataFrame(
                {
                    "time_idx": time_idx,
                    "device_id": device_name,
                    column: values.reshape(-1),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _price_df(
    agile: np.ndarray, device_names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # agile shape: [2, day, 48]
    if agile.ndim != 3 or agile.shape[0] < 2:
        raise ValueError("agile data must have shape [2, day, 48].")
    import_price = agile[0]
    export_price = agile[1]

    days, steps = import_price.shape
    if steps != 48:
        raise ValueError(f"Expected 48 steps/day for agile prices but found {steps}.")

    total_rows = days * steps
    time_idx = np.arange(total_rows, dtype=int)

    import_frames = []
    export_frames = []
    for device_name in device_names:
        import_frames.append(
            pd.DataFrame(
                {
                    "time_idx": time_idx,
                    "device_id": device_name,
                    "import_price": import_price.reshape(-1),
                }
            )
        )
        export_frames.append(
            pd.DataFrame(
                {
                    "time_idx": time_idx,
                    "device_id": device_name,
                    "export_price": export_price.reshape(-1),
                }
            )
        )
    return (
        pd.concat(import_frames, ignore_index=True),
        pd.concat(export_frames, ignore_index=True),
    )


def _temperature_df(temp: np.ndarray) -> pd.DataFrame:
    # site-level temperature to avoid temperature schema oneOf overlap on device_id.
    return pd.DataFrame(
        {
            "time_idx": np.arange(temp.shape[0] * temp.shape[1], dtype=int),
            "outdoor_temp": temp.reshape(-1),
        }
    )


def _write_manifest(path: Path, *, days_used: int, n_devices: int) -> None:
    manifest = {
        "schema_version": "0.1.0",
        "dataset_id": "env_npy_example_6_nodes_csv_v0_1",
        "episode_length": TARGET_EPISODE_LENGTH,
        "block_contract_variant": DEFAULT_CONTRACT_VARIANT,
        "signal_units": {
            "import_price": "gbp_per_kwh",
            "export_price": "gbp_per_kwh",
            "demand": "kw",
            "solar": "kw",
            "outdoor_temp": "celsius",
        },
        "time_axis": {"type": "index", "step": 1},
        "files": {
            "import_price": "import_price.csv",
            "export_price": "export_price.csv",
            "demand": "demand.csv",
            "solar": "solar.csv",
            "temperature": "temperature.csv",
        },
        "signal_mappings": {
            "import_price": {
                "time_col": "time_idx",
                "device_id_col": "device_id",
                "import_price_col": "import_price",
            },
            "export_price": {
                "time_col": "time_idx",
                "device_id_col": "device_id",
                "export_price_col": "export_price",
            },
            "demand": {
                "time_col": "time_idx",
                "device_id_col": "device_id",
                "demand_col": "demand",
            },
            "solar": {
                "time_col": "time_idx",
                "device_id_col": "device_id",
                "solar_col": "solar",
            },
            "temperature": {
                "time_col": "time_idx",
                "temperature_col": "outdoor_temp",
            },
        },
        "preprocessing": {
            "pipeline": [
                {
                    "name": "resample_to_episode_length",
                    "target_steps_per_day": TARGET_EPISODE_LENGTH,
                    "source_steps_per_day": {
                        "import_price": 48,
                        "export_price": 48,
                        "demand": 24,
                        "solar": 24,
                        "temperature": 24,
                    },
                },
                {
                    "name": "synthesize_demand_from_price_solar",
                    "seed": 42,
                    "randomize": True,
                    "min_factor": 0.7,
                    "max_factor": 1.3,
                    "clip_nonnegative": True,
                },
            ]
        },
        "source_notes": {
            "days_used": days_used,
            "num_devices": n_devices,
            "raw_steps_per_day": {
                "import_price": 48,
                "export_price": 48,
                "demand": 24,
                "solar": 24,
                "temperature": 24,
            },
            "design": "Store raw cadence CSV; apply interpolation/synthesis in validator preprocessing stage.",
        },
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_agent_config(path: Path) -> None:
    config_py = """config = {
    "agent_configs": [
        {
            "agent_name": "home_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 8.0,
                    "max_power": 3.5,
                    "end_soc_target": 4.0,
                    "solar_scaler": 0.8,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 3.8,
                    "p_rated_ref": 3.8,
                    "c_th": 2.0,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 9.0,
                    "max_power": 4.0,
                    "end_soc_target": 4.5,
                    "solar_scaler": 1.0,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 4.0,
                    "p_rated_ref": 4.0,
                    "c_th": 2.1,
                    "r_th": 5.2,
                    "cop": 2.2,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
            ],
        },
        {
            "agent_name": "home_2",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 7.5,
                    "max_power": 3.2,
                    "end_soc_target": 3.75,
                    "solar_scaler": 1.1,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 3.6,
                    "p_rated_ref": 3.6,
                    "c_th": 1.9,
                    "r_th": 4.8,
                    "cop": 2.3,
                    "theta_r": 19.5,
                    "end_temp_target": 19.5,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
            ],
        },
    ],
    "block_contract_variant": "hems-block-signals",
}
"""
    path.write_text(config_py, encoding="utf-8")


def _write_readme(path: Path, *, days_used: int, n_devices: int) -> None:
    path.write_text(
        f"""# example_6_nodes_csv

Canonical validation-ready dataset derived from legacy `.npy` arrays in `src/sageflex/data/envs`.

This dataset stores raw source cadence and delegates interpolation/synthesis to validator preprocessing.

## Files

- `manifest.json`
- `agent_config.py`
- `import_price.csv` (raw 48 steps/day)
- `export_price.csv` (raw 48 steps/day)
- `demand.csv` (raw 24 steps/day placeholder)
- `solar.csv` (raw 24 steps/day)
- `temperature.csv` (raw 24 steps/day)

## Pre-validation preprocessing

Configured in `manifest.json` under `preprocessing.pipeline`:

- resample raw cadence to `episode_length={TARGET_EPISODE_LENGTH}`
- synthesize demand from price + solar with randomness
- clip synthesized demand to `>=0` for schema compatibility

## Dataset size

- Days used: `{days_used}`
- Devices: `{n_devices}`

## Validate

```bash
uv run python src/sageflex/data/validation/validator.py \\
  src/sageflex/data/envs/example_6_nodes_csv \\
  --config src/sageflex/data/envs/example_6_nodes_csv/agent_config.py
```
""",
        encoding="utf-8",
    )


def build_example_6_node_dataset(outdir: Path = OUTDIR) -> None:
    _ensure_dir(outdir)
    _clear_previous_outputs(outdir)

    agile, pv, temp, wind = _load_arrays()
    days_used = _days_available(agile, pv, temp, wind)

    agile = agile[:, :days_used, :]
    pv = pv[:days_used, :]
    temp = temp[:days_used, :]
    wind = wind[:days_used, :]

    import_price_df, export_price_df = _price_df(agile, CSV_DEVICE_IDS)
    solar_df = _per_device_df(pv, "solar", CSV_DEVICE_IDS, steps_per_day=24)
    # Placeholder raw demand (wind-derived, non-negative). Validation preprocessing can override this.
    demand_df = _per_device_df(
        np.maximum(0.0, 0.6 + 1.8 * wind), "demand", CSV_DEVICE_IDS, steps_per_day=24
    )
    temp_df = _temperature_df(temp)

    import_price_df.to_csv(outdir / "import_price.csv", index=False)
    export_price_df.to_csv(outdir / "export_price.csv", index=False)
    solar_df.to_csv(outdir / "solar.csv", index=False)
    demand_df.to_csv(outdir / "demand.csv", index=False)
    temp_df.to_csv(outdir / "temperature.csv", index=False)

    _write_manifest(
        outdir / "manifest.json", days_used=days_used, n_devices=len(CSV_DEVICE_IDS)
    )
    _write_agent_config(outdir / "agent_config.py")
    _write_readme(outdir / "README.md", days_used=days_used, n_devices=len(CSV_DEVICE_IDS))

    print(f"Wrote raw-cadence csv dataset to: {outdir}")
    print(f"- days used: {days_used}")
    print(f"- price steps/day: 48")
    print(f"- demand/solar/temp steps/day: 24")
    print(f"- preprocessing target steps/day: {TARGET_EPISODE_LENGTH}")


def main() -> int:
    build_example_6_node_dataset()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
