#!/usr/bin/env python3
"""Create the verified default-data packages required by CI configs."""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import verify_data_package
from sageflex.algorithm_tools.configuration import load_config


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DIFFERENTIABILITY_TUTORIAL_CONFIG = (
    REPOSITORY_ROOT / "docs/tutorials/examples/differentiability_tutorial.py"
)
CERTIFIED_HEMS_SOURCE = (
    REPOSITORY_ROOT
    / "src"
    / "sageflex"
    / "examples"
    / "datasets"
    / "certified_hems"
)
CERTIFIED_HEMS_FILES = (
    "agent.csv",
    "demand.csv",
    "solar.csv",
    "heat_pump.csv",
)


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
        uses_certified_hems_fixture = any(
            Path(config.config_source_path).resolve()
            == DIFFERENTIABILITY_TUTORIAL_CONFIG
            for config in configs
        )
        if uses_certified_hems_fixture and len(configs) != 1:
            raise ValueError(
                "The differentiability tutorial must own its numerical fixture "
                "package without sharing that destination with another config."
            )
        if not destination.exists() or not any(destination.iterdir()):
            if uses_certified_hems_fixture:
                answers = iter(
                    (
                        str(int(episode_hours)),
                        str(int(interval_minutes)),
                        "1",  # The numerical fixture covers exactly one episode.
                        "yes",  # Use the retained derivative-check source.
                        "yes",  # Agent tariffs are custom.
                        "1-3",  # Demand, solar, and heat-pump groups.
                        "no",  # All selected device profiles are custom.
                        "1",  # One retained trajectory for every group.
                    )
                )
            else:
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
            if uses_certified_hems_fixture:
                for filename in CERTIFIED_HEMS_FILES:
                    shutil.copyfile(
                        CERTIFIED_HEMS_SOURCE / filename,
                        destination / filename,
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
