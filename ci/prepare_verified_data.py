#!/usr/bin/env python3
"""Create the verified default-data packages required by CI configs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.examples.datasets import realistic_default
from sageflex.data.verification import verify_data_package
from sageflex.algorithm_tools.configuration import load_config


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    grouped: dict[Path, list[Any]] = defaultdict(list)
    for config_path in _arguments().configs:
        config = load_config(str(config_path))
        destination = resolve_config_data_path(
            config.data_path,
            config_path=config.config_source_path,
        )
        grouped[destination].append(config)

    for destination, configs in grouped.items():
        if not destination.exists() or not any(destination.iterdir()):
            destination.mkdir(parents=True, exist_ok=True)
            steps = 8 * round(max(config.hours for config in configs) / 0.25)
            for path in realistic_default().glob("*.csv"):
                frame = pd.read_csv(path)
                rows = frame[frame.time_idx < steps]
                rows.to_csv(destination / path.name, index=False)
                if path.name == "demand.csv":
                    network = rows.rename(columns={"device_id": "network_profile_id"})
                    for level in ("distribution", "transmission"):
                        network.to_csv(destination / f"{level}_demand.csv", index=False)
        for config in configs:
            verify_data_package(
                destination,
                config=config, interval_seconds=900, independent_segment_seconds=86400,
                print_fn=lambda _: None,
            )
        print(f"CI data ready: {destination}")


if __name__ == "__main__":
    main()
