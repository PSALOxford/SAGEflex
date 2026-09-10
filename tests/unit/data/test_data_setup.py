"""One public workflow check for reusable data authoring and verification."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex.data.setup import (
    CERTIFICATE_FILENAME,
    initialise_data_package,
    require_verified_data,
    verify_data_package,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs import HEMS


ROOT = Path(__file__).resolve().parents[3]


class NonpositiveTariffHEMS(HEMS):
    agent_spec = replace(HEMS.agent_spec, profile_schema=replace(
        HEMS.agent_spec.profile_schema,
        signals=tuple(
            replace(signal, maximum=0.0) if signal.name == "import_price" else signal
            for signal in HEMS.agent_spec.profile_schema.signals
        ),
    ))


class NonnegativeTariffHEMS(HEMS):
    agent_spec = replace(HEMS.agent_spec, profile_schema=replace(
        HEMS.agent_spec.profile_schema,
        signals=tuple(
            replace(signal, minimum=0.0) if signal.name == "import_price" else signal
            for signal in HEMS.agent_spec.profile_schema.signals
        ),
    ))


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

    # A generic pool keeps its unused built-in network groups when checked for HEMS.
    certificate_path = destination / CERTIFICATE_FILENAME
    assert stat.S_IMODE(certificate_path.stat().st_mode) == stat.S_IMODE((destination / "manifest.json").stat().st_mode)
    if os.name != "nt":
        certificate_path.chmod(0o640)
    certificate_mode = stat.S_IMODE(certificate_path.stat().st_mode)
    hems_config = SimpleNamespace(environment=HEMS, environment_options={})
    checked = verify_data_package(destination, config=hems_config, print_fn=lambda _: None)
    assert set(checked["groups"]) == set(certificate["groups"])
    assert stat.S_IMODE(certificate_path.stat().st_mode) == certificate_mode
    certificate_bytes = (destination / CERTIFICATE_FILENAME).read_bytes()

    hems_config.environment = NonpositiveTariffHEMS
    with pytest.raises(ValueError, match="import_price"):
        verify_data_package(destination, config=hems_config, print_fn=lambda _: None)
    assert (destination / CERTIFICATE_FILENAME).read_bytes() == certificate_bytes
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


def test_init_default_data_respects_custom_signal_bounds(tmp_path: Path) -> None:
    (tmp_path / "src/sageflex").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'sageflex'\n")
    config = SimpleNamespace(
        environment=NonnegativeTariffHEMS, environment_options={},
        config_source_path=str(tmp_path / "experiment.py"), data_path="profiles",
    )
    answers = iter(("24", "15", "2", "no"))
    with pytest.raises(ValueError, match="defaults do not match.*agent"):
        initialise_data_package(
            config=config, input_fn=lambda _: next(answers), print_fn=lambda _: None,
        )
    assert not (tmp_path / "data/profiles").exists()
