"""One public workflow check for reusable data authoring and verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from sageflex.data.setup import (
    CERTIFICATE_FILENAME,
    initialise_data_package,
    require_verified_data,
    verify_data_package,
)
from sageflex.envs.device_catalog import build_profile_requirements


ROOT = Path(__file__).resolve().parents[3]


def test_init_verify_and_stale_certificate_boundary(tmp_path: Path) -> None:
    destination = tmp_path / "profiles"
    answers = iter(
        (
            "24",  # episode hours
            "15",  # resolution in minutes
            "2",  # chronological episodes
            "no",  # use all compatible bundled defaults; skip detailed menus
        )
    )
    initialise_data_package(
        destination,
        input_fn=lambda _: next(answers),
        print_fn=lambda _: None,
    )
    certificate = verify_data_package(destination, print_fn=lambda _: None)
    requirements = build_profile_requirements(
        [
            {
                "agent_name": "home",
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
        ]
    )

    assert certificate["status"] == "passed"
    assert (destination / CERTIFICATE_FILENAME).is_file()
    require_verified_data(destination, requirements)

    demand_path = destination / "demand.csv"
    demand_path.write_bytes(demand_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed after verification"):
        require_verified_data(destination, requirements)

    bundled_source = ROOT / "src/sageflex/data/envs/example_device_data"
    with pytest.raises(FileNotFoundError, match="missing data-plan.json"):
        require_verified_data(bundled_source, requirements)
