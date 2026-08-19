"""Convert the read-only standalone IEEE-123 profiles into a SAGEflex package."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd


NUM_AGENTS = 1000
NUM_DAYS = 396
STEPS_PER_DAY = 96
SOLAR_FLUCTUATION_ENVELOPE = 1.3


def _profile_matrix(profile_values: np.ndarray) -> np.ndarray:
    """Convert day/agent/step values to agent/chronological-step values."""
    expected_shape = (NUM_DAYS, NUM_AGENTS, STEPS_PER_DAY)
    if profile_values.shape != expected_shape:
        raise ValueError(
            f"Expected standalone profile shape {expected_shape}, got "
            f"{profile_values.shape}."
        )
    return np.transpose(profile_values, (1, 0, 2)).reshape(NUM_AGENTS, -1)


def _write_shared_profile(
    path: Path,
    id_column: str,
    signal_columns: dict[str, np.ndarray],
) -> None:
    timeline_size = NUM_DAYS * STEPS_PER_DAY
    frame = pd.DataFrame(
        {
            "time_idx": np.arange(timeline_size, dtype=np.int64),
            id_column: "profile_0",
            **signal_columns,
        }
    )
    frame.to_csv(path, index=False, float_format="%.9g")


def _write_agent_profiles(
    path: Path,
    signal_column: str,
    profile_values: np.ndarray,
    *,
    profiles_per_chunk: int = 20,
) -> None:
    """Write 1000 long-form profiles without materialising one giant frame."""
    timeline_size = NUM_DAYS * STEPS_PER_DAY
    if profile_values.shape != (NUM_AGENTS, timeline_size):
        raise ValueError(
            f"Expected profile matrix {(NUM_AGENTS, timeline_size)}, got "
            f"{profile_values.shape}."
        )
    wrote_header = False
    for start in range(0, NUM_AGENTS, profiles_per_chunk):
        stop = min(start + profiles_per_chunk, NUM_AGENTS)
        source_ids = np.asarray(
            [f"profile_{index:04d}" for index in range(start, stop)],
            dtype=object,
        )
        frame = pd.DataFrame(
            {
                "time_idx": np.tile(
                    np.arange(timeline_size, dtype=np.int64), stop - start
                ),
                "device_id": np.repeat(source_ids, timeline_size),
                signal_column: profile_values[start:stop].reshape(-1),
            }
        )
        frame.to_csv(
            path,
            mode="w" if not wrote_header else "a",
            header=not wrote_header,
            index=False,
            float_format="%.9g",
        )
        wrote_header = True


def prepare_profiles(reference_root: Path, package_root: Path) -> None:
    """Build CSV values from one current standalone environment instance."""
    if not (reference_root / "sageflex_environments").is_dir():
        raise FileNotFoundError(
            f"Standalone environment package not found below {reference_root}."
        )
    required_templates = {
        "agent.csv",
        "demand.csv",
        "solar.csv",
        "heat_pump.csv",
        "distribution_demand.csv",
        "manifest.json",
        "data-plan.json",
    }
    missing = sorted(
        filename
        for filename in required_templates
        if not (package_root / filename).is_file()
    )
    if missing:
        raise FileNotFoundError(
            "Run sageflex init-data with the IEEE-123 reproduction config first; "
            f"missing={missing}."
        )
    verification_path = package_root / "verification.json"
    if verification_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite verified data: {verification_path}."
        )

    sys.path.insert(0, str(reference_root))
    reference_environment_module = importlib.import_module(
        "sageflex_environments.distnet_env"
    )
    reference_environment_class = getattr(
        reference_environment_module, "DistNetEnv"
    )

    environment = reference_environment_class(
        num_agents=NUM_AGENTS,
        mode="train",
        network_name="ieee123",
        data_size=NUM_DAYS,
        test_prop=0.0,
        action_type="continuous",
    )

    maximum_power_kW = np.asarray(environment.max_power_list, dtype=np.float32)
    solar_scale = np.asarray(environment.solar_scaler_list, dtype=np.float32)
    demand = _profile_matrix(
        np.asarray(environment.demand_profile, dtype=np.float32)
    ) / maximum_power_kW[:, None]
    solar = _profile_matrix(
        np.asarray(environment.solar_profile, dtype=np.float32)
    ) / (
        maximum_power_kW[:, None]
        * solar_scale[:, None]
        * SOLAR_FLUCTUATION_ENVELOPE
    )
    tolerance = 2.0e-6
    if demand.min() < -tolerance or demand.max() > 1.0 + tolerance:
        raise ValueError("Converted demand values fall outside [0, 1].")
    if solar.min() < -tolerance or solar.max() > 1.0 + tolerance:
        raise ValueError("Converted solar values fall outside [0, 1].")

    import_price = np.asarray(
        environment.import_price[:, 0, :], dtype=np.float32
    ).reshape(-1)
    export_price = np.asarray(
        environment.export_price[:, 0, :], dtype=np.float32
    ).reshape(-1)
    outdoor_temperature = np.asarray(
        environment.outdoor_temp_profile[:, 0, :], dtype=np.float32
    ).reshape(-1)
    timeline_size = NUM_DAYS * STEPS_PER_DAY

    _write_shared_profile(
        package_root / "agent.csv",
        "agent_id",
        {
            "import_price__GBP_per_kWh": import_price,
            "export_price__GBP_per_kWh": export_price,
        },
    )
    _write_agent_profiles(
        package_root / "demand.csv",
        "demand__unitless",
        demand,
    )
    _write_agent_profiles(
        package_root / "solar.csv",
        "solar__unitless",
        solar,
    )
    _write_shared_profile(
        package_root / "heat_pump.csv",
        "device_id",
        {"outdoor_temp__degC": outdoor_temperature},
    )
    _write_shared_profile(
        package_root / "distribution_demand.csv",
        "network_profile_id",
        {"demand__unitless": np.ones(timeline_size, dtype=np.float32)},
    )
    print(f"Prepared standalone IEEE-123 profiles in {package_root}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the standalone GradMA IEEE-123 profile package."
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path.home() / "GradMA",
    )
    parser.add_argument("--package-root", type=Path, required=True)
    arguments = parser.parse_args()
    prepare_profiles(
        arguments.reference_root.expanduser().resolve(),
        arguments.package_root.expanduser().resolve(),
    )


if __name__ == "__main__":
    main()
