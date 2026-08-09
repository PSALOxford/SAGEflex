#!/usr/bin/env python3
"""Create the verified default-data packages required by CI configs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.data.setup import initialise_data_package, verify_data_package
from sageflex.utils.config_loader import load_config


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
            config_path=config.source_path,
        )
        grouped[destination].append(config)

    for destination, configs in grouped.items():
        episode_hours = max(float(config.hours) for config in configs)
        if not episode_hours.is_integer():
            raise ValueError(
                "CI data setup requires config.hours to be a whole number; "
                f"received hours={episode_hours}."
            )
        interval_minutes = float(configs[0].dt) * 60.0
        if not interval_minutes.is_integer():
            raise ValueError(
                "CI data setup requires config.dt to resolve to whole minutes; "
                f"received dt={configs[0].dt}."
            )
        if any(config.dt != configs[0].dt for config in configs[1:]):
            raise ValueError(
                f"Configs sharing {destination} must use the same dt in CI."
            )
        if not destination.exists() or not any(destination.iterdir()):
            answers = iter(
                (
                    str(int(episode_hours)),
                    str(int(interval_minutes)),
                    "8",
                    "no",
                    "yes",
                )
            )
            initialise_data_package(
                config=configs[0],
                input_fn=lambda _: next(answers),
                print_fn=lambda _: None,
            )
        for config in configs:
            verify_data_package(
                destination,
                config=config,
                print_fn=lambda _: None,
            )
        print(f"CI data ready: {destination}")


if __name__ == "__main__":
    main()
