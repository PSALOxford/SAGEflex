"""One public workflow check for reusable data authoring and verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sageflex.data.setup import (
    CERTIFICATE_FILENAME,
    initialise_data_package,
    require_verified_data,
    verify_data_package,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs.device_catalog import build_profile_requirements


ROOT = Path(__file__).resolve().parents[3]


def test_installed_init_data_discovers_checkout_from_working_directory(
    tmp_path: Path, monkeypatch,
) -> None:
    from sageflex.data import profile_manifest

    checkout = tmp_path / "checkout"
    (checkout / "src" / "sageflex").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\nname = 'sageflex'\n")
    monkeypatch.chdir(checkout)
    # A wheel's module lives outside the checkout, unlike an editable install.
    monkeypatch.setattr(profile_manifest, "__file__", str(tmp_path / "site-packages/sageflex/data/profile_manifest.py"))
    answers = iter(("profiles", "24", "15", "2", "no"))
    destination = initialise_data_package(
        input_fn=lambda _: next(answers), print_fn=lambda _: None,
    )
    assert destination == checkout / "data" / "profiles"
    assert (destination / "data-plan.json").is_file()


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
    plan = json.loads((destination / "data-plan.json").read_text())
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
    assert certificate["groups"]["demand"]["source_count"] == 20
    assert certificate["groups"]["agent"]["source_count"] == 1
    assert certificate["groups"]["solar"]["source_count"] == 1
    assert certificate["groups"]["heat_pump"]["source_count"] == 1
    assert plan["groups"]["demand"] == {
        "origin": "bundled_default",
        "source_count": 20,
        "unique_episode_count": 365,
        "interpolated": False,
        "repeated": False,
        "source_interval_seconds": 900,
    }
    materialized_manifest = json.loads((destination / "manifest.json").read_text())
    assert materialized_manifest["time_axis"]["independent_segment_seconds"] == 86400
    assert (destination / CERTIFICATE_FILENAME).is_file()
    require_verified_data(destination, requirements)

    demand_path = destination / "demand.csv"
    demand_path.write_bytes(demand_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed after verification"):
        require_verified_data(destination, requirements)

    bundled_source = ROOT / "src/sageflex/data/envs/realistic_default_data"
    with pytest.raises(FileNotFoundError, match="missing data-plan.json"):
        require_verified_data(bundled_source, requirements)

    with pytest.raises(ValueError, match="would cross a source boundary"):
        GrainEpisodeProvider(
            agent_configs=[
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
            ],
            profile_requirements=requirements,
            profile_assignments={
                "path": destination,
                "assignment": {
                    "agents": "shared",
                    "devices": {
                        "demand": "shared",
                        "solar": "shared",
                        "heat_pump": "shared",
                    },
                    "network": {},
                },
                "assignment_seed": 0,
            },
            episode_length=192,
            num_parallel_envs=1,
        )

    crossing_answers = iter(
        (
            "48",  # episode hours
            "15",  # resolution in minutes
            "2",  # chronological episodes
            "no",  # use all compatible bundled defaults
        )
    )
    with pytest.raises(ValueError, match="would cross a source boundary"):
        initialise_data_package(
            tmp_path / "crossing-profiles",
            input_fn=lambda _: next(crossing_answers),
            print_fn=lambda _: None,
        )
