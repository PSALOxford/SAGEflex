from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "csv_converted"

# Keep raw source cadence in CSV; preprocessing in validator upsamples to this target.
TARGET_EPISODE_LENGTH = 96
DEFAULT_CONTRACT_VARIANT = "hems-block-signals"

DEVICE_CONFIGS: list[dict[str, Any]] = [
    {
        "type": "battery",
        "device_name": "battery_main",
        "capacity": 10.0,
        "max_power": 5.0,
        "solar_scaler": 1.0,
    },
    {
        "type": "heat_pump",
        "device_name": "heat_pump_main",
        "p_rated": 4.0,
        "solar_scaler": 1.0,
    },
]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _clear_previous_outputs(outdir: Path) -> None:
    for name in (
        "price.csv",
        "demand.csv",
        "solar.csv",
        "temperature.csv",
        "manifest.json",
        "agent_config.py",
        "README.md",
        "PIPELINE_ALIGNMENT.md",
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


def _price_df(agile: np.ndarray, device_names: list[str]) -> pd.DataFrame:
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

    frames = []
    for device_name in device_names:
        frames.append(
            pd.DataFrame(
                {
                    "time_idx": time_idx,
                    "device_id": device_name,
                    "import_price": import_price.reshape(-1),
                    "export_price": export_price.reshape(-1),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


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
        "dataset_id": "env_npy_csv_converted_v0_1",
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
            "price": "price.csv",
            "demand": "demand.csv",
            "solar": "solar.csv",
            "temperature": "temperature.csv",
        },
        "signal_mappings": {
            "price": {
                "time_col": "time_idx",
                "device_id_col": "device_id",
                "import_price_col": "import_price",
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
                        "price": 48,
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
                "price": 48,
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
            "agent_name": "site_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 10.0,
                    "max_power": 5.0,
                    "solar_scaler": 1.0,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 4.0,
                    "solar_scaler": 1.0,
                },
            ],
        }
    ],
    "block_contract_variant": "hems-block-signals",
}
"""
    path.write_text(config_py, encoding="utf-8")


def _write_readme(path: Path, *, days_used: int, n_devices: int) -> None:
    path.write_text(
        f"""# csv_converted

Canonical validation-ready dataset derived from legacy `.npy` arrays in `src/sageflex/data/envs`.

This dataset now stores raw sensible source cadence and delegates interpolation/synthesis to validator preprocessing.

## Files

- `manifest.json`
- `agent_config.py`
- `price.csv` (raw 48 steps/day)
- `demand.csv` (raw 24 steps/day placeholder)
- `solar.csv` (raw 24 steps/day)
- `temperature.csv` (raw 24 steps/day)
- `PIPELINE_ALIGNMENT.md`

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
uv run python src/sageflex/data/validation/validator.py \
  src/sageflex/data/envs/csv_converted \
  --config src/sageflex/data/envs/csv_converted/agent_config.py
```
""",
        encoding="utf-8",
    )


def _write_alignment_notes(path: Path) -> None:
    path.write_text(
        """# Pipeline Alignment Findings

## Change implemented

Interpolation and demand synthesis have been moved from conversion time to validation-time preprocessing.

This means:

- CSV files stay close to raw source cadence (48/day for price, 24/day for solar/temp)
- Manifest `preprocessing` toggles control transformation behavior before schema/inter-file checks

## Why interpolation still exists

SAGEflex runtime uses variable `episode_length` via `hours` and `dt`.
Raw sources are fixed cadence, so interpolation is the current bridge to runtime cadence.

## Current demand behavior

Runtime currently synthesizes demand from import price and solar with randomness in `generate_demand_profile_simple`.
The validator preprocessing mirrors that behavior (with optional non-negative clipping for schema compatibility).

## Toggle points

In `manifest.json`:

- `preprocessing.pipeline[...].name == "resample_to_episode_length"`
- `preprocessing.pipeline[...].name == "synthesize_demand_from_price_solar"`

so these can be turned on/off without rewriting raw CSV files.
""",
        encoding="utf-8",
    )


def main() -> int:
    _ensure_dir(OUTDIR)
    _clear_previous_outputs(OUTDIR)

    agile, pv, temp, wind = _load_arrays()
    days_used = _days_available(agile, pv, temp, wind)

    agile = agile[:, :days_used, :]
    pv = pv[:days_used, :]
    temp = temp[:days_used, :]
    wind = wind[:days_used, :]

    device_names = [str(cfg["device_name"]) for cfg in DEVICE_CONFIGS]

    price_df = _price_df(agile, device_names)
    solar_df = _per_device_df(pv, "solar", device_names, steps_per_day=24)
    # Placeholder raw demand (wind-derived, non-negative). Validation preprocessing can override this.
    demand_df = _per_device_df(
        np.maximum(0.0, 0.6 + 1.8 * wind), "demand", device_names, steps_per_day=24
    )
    temp_df = _temperature_df(temp)

    price_df.to_csv(OUTDIR / "price.csv", index=False)
    solar_df.to_csv(OUTDIR / "solar.csv", index=False)
    demand_df.to_csv(OUTDIR / "demand.csv", index=False)
    temp_df.to_csv(OUTDIR / "temperature.csv", index=False)

    _write_manifest(
        OUTDIR / "manifest.json", days_used=days_used, n_devices=len(device_names)
    )
    _write_agent_config(OUTDIR / "agent_config.py")
    _write_readme(
        OUTDIR / "README.md", days_used=days_used, n_devices=len(device_names)
    )
    _write_alignment_notes(OUTDIR / "PIPELINE_ALIGNMENT.md")

    print(f"Wrote raw-cadence csv dataset to: {OUTDIR}")
    print(f"- days used: {days_used}")
    print(f"- price steps/day: 48")
    print(f"- demand/solar/temp steps/day: 24")
    print(f"- preprocessing target steps/day: {TARGET_EPISODE_LENGTH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
