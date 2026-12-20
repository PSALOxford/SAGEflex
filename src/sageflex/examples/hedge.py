#!/usr/bin/env python3
"""Fill SAGEflex demand and solar templates from one HEDGE NPZ archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dataset_path", type=Path)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"Expected one JSON object in {path}.")
    return document


def _require_archive_channel(
    archive: Any,
    channel: str,
    expected_shape: tuple[int, int, int] | None = None,
) -> np.ndarray:
    if channel not in archive:
        raise ValueError(f"HEDGE archive is missing {channel!r}.")
    channel_values = np.asarray(archive[channel], dtype=np.float64)
    if channel_values.ndim != 3:
        raise ValueError(
            f"HEDGE {channel} must have shape (days, homes, steps); "
            f"received {channel_values.shape}."
        )
    if expected_shape is not None and channel_values.shape != expected_shape:
        raise ValueError(
            f"HEDGE {channel} shape {channel_values.shape} does not match "
            f"loads shape {expected_shape}."
        )
    if not np.isfinite(channel_values).all() or np.any(channel_values < 0.0):
        raise ValueError(f"HEDGE {channel} must be finite and non-negative.")
    return channel_values


def _require_interval_minutes(archive: Any) -> int:
    if "interval_minutes" not in archive:
        raise ValueError("HEDGE archive is missing interval_minutes metadata.")
    interval_array = np.asarray(archive["interval_minutes"])
    if interval_array.ndim != 0:
        raise ValueError("HEDGE interval_minutes must be one scalar integer.")
    interval_scalar = interval_array.item()
    if isinstance(interval_scalar, (bool, np.bool_)):
        raise ValueError("HEDGE interval_minutes must be a positive integer.")
    try:
        interval_float = float(interval_scalar)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "HEDGE interval_minutes must be a positive integer."
        ) from error
    if (
        not np.isfinite(interval_float)
        or interval_float <= 0.0
        or not interval_float.is_integer()
    ):
        raise ValueError("HEDGE interval_minutes must be a positive integer.")
    return int(interval_float)


def _normalized_profiles(
    interval_energy_kwh: np.ndarray,
    *,
    interval_minutes: int,
    channel: str,
) -> tuple[np.ndarray, np.ndarray]:
    interval_hours = interval_minutes / 60.0
    power_kw = interval_energy_kwh / interval_hours
    # Preserve each home's HEDGE shape while moving its physical maximum into
    # the explicit device configuration where SAGEflex records static units.
    home_major_power = power_kw.transpose(1, 0, 2).reshape(power_kw.shape[1], -1)
    peak_power_kw = home_major_power.max(axis=1)
    if np.any(peak_power_kw <= 0.0):
        invalid_homes = np.flatnonzero(peak_power_kw <= 0.0).tolist()
        raise ValueError(
            f"HEDGE {channel} is zero for complete homes {invalid_homes}; "
            "a normalized profile cannot preserve their physical scale."
        )
    normalized_profiles = home_major_power / peak_power_kw[:, None]
    return normalized_profiles.astype(np.float32), peak_power_kw.astype(np.float32)


def _write_profile_csv(
    output_path: Path,
    normalized_profiles: np.ndarray,
    *,
    signal_column: str,
) -> None:
    source_count, timeline_steps = normalized_profiles.shape
    profile_frame = pd.DataFrame(
        {
            "time_idx": np.tile(np.arange(timeline_steps), source_count),
            "device_id": np.repeat(
                [f"hedge_home_{home_index:03d}" for home_index in range(source_count)],
                timeline_steps,
            ),
            signal_column: normalized_profiles.reshape(-1),
        }
    )
    profile_frame.to_csv(
        output_path,
        index=False,
        float_format="%.8g",
        lineterminator="\n",
    )


def convert_hedge_archive(
    archive_path: Path,
    dataset_path: Path,
) -> pd.DataFrame:
    """Convert exact-resolution HEDGE energy channels into initialized templates."""
    dataset_root = dataset_path.resolve()
    plan = _read_json(dataset_root / "data-plan.json")
    manifest = _read_json(dataset_root / "manifest.json")
    plan_groups = plan.get("groups")
    manifest_groups = manifest.get("groups")
    if not isinstance(plan_groups, dict) or not isinstance(manifest_groups, dict):
        raise TypeError("Initialized package has invalid group documents.")
    for group_name in ("demand", "solar"):
        group_plan = plan_groups.get(group_name)
        if not isinstance(group_plan, dict) or group_plan.get("origin") != "user":
            raise ValueError(
                f"Run init-data with {group_name} selected as custom before conversion."
            )

    with np.load(archive_path, allow_pickle=False) as archive:
        residential_energy = _require_archive_channel(archive, "loads")
        solar_energy = _require_archive_channel(
            archive,
            "gen",
            expected_shape=residential_energy.shape,
        )
        interval_minutes = _require_interval_minutes(archive)

    day_count, home_count, steps_per_day = residential_energy.shape
    expected_shape = (
        int(plan["episode_count"]),
        int(plan_groups["demand"]["requested_source_count"]),
        int(plan["episode_steps"]),
    )
    if (day_count, home_count, steps_per_day) != expected_shape:
        raise ValueError(
            "HEDGE archive must match the initialized package exactly: "
            f"expected (days, homes, steps)={expected_shape}, received "
            f"{residential_energy.shape}. Generate the archive again; user data "
            "is not silently interpolated, repeated, or truncated."
        )
    if int(plan_groups["solar"]["requested_source_count"]) != home_count:
        raise ValueError("Demand and solar templates must request the same home count.")
    if interval_minutes != int(plan["interval_minutes"]):
        raise ValueError(
            f"HEDGE interval is {interval_minutes} minutes but the initialized "
            f"package requires {plan['interval_minutes']} minutes."
        )

    demand_profiles, demand_peak_kw = _normalized_profiles(
        residential_energy,
        interval_minutes=interval_minutes,
        channel="loads",
    )
    solar_profiles, solar_peak_kw = _normalized_profiles(
        solar_energy,
        interval_minutes=interval_minutes,
        channel="gen",
    )
    _write_profile_csv(
        dataset_root / manifest_groups["demand"]["file"],
        demand_profiles,
        signal_column="demand__unitless",
    )
    _write_profile_csv(
        dataset_root / manifest_groups["solar"]["file"],
        solar_profiles,
        signal_column="solar__unitless",
    )
    return pd.DataFrame(
        {
            "source_id": [f"hedge_home_{home_index:03d}" for home_index in range(home_count)],
            "demand_peak_power_kW": demand_peak_kw,
            "solar_peak_power_kW": solar_peak_kw,
        }
    )


def main() -> None:
    args = _arguments()
    scale_table = convert_hedge_archive(args.archive, args.dataset_path)
    print(scale_table.to_string(index=False))
    print("\nTemplates filled. Run sageflex verify-data next.")


if __name__ == "__main__":
    main()
