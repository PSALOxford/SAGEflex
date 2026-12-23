"""One public workflow check for reusable data authoring and verification."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import (
    CERTIFICATE_FILENAME,
    require_verified_data,
    verify_data_package,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.assignments import build_profile_requirements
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


def test_init_data_explicit_subpath_uses_configured_data_directory(
    tmp_path: Path, monkeypatch,
) -> None:
    (tmp_path / "src/sageflex").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'sageflex'\n")
    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(
        environment=HEMS, environment_options={},
        config_source_path=str(tmp_path / "experiment.py"), data_path="profiles",
    )
    answers = iter(("24", "15", "2", "no"))
    destination = initialise_data_package(
        "profiles", config=config,
        input_fn=lambda _: next(answers), print_fn=lambda _: None,
    )

    assert destination == tmp_path / "data/profiles"
    assert not (tmp_path / "profiles").exists()
    instructions = (destination / "README.md").read_text(encoding="utf-8")
    assert "sageflex verify-data . --config ../../experiment.py" in instructions
    certificate = verify_data_package(destination, config=config, print_fn=lambda _: None)
    assert certificate["status"] == "passed"


def test_reverified_network_profiles_follow_their_manifest_names(tmp_path, monkeypatch):
    import pandas as pd
    from sageflex import build_episode_provider
    from sageflex.algorithms.ippo import IPPO
    from sageflex.envs import TransDistNetEnv
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    config = three_site_dispatch(TransDistNetEnv, IPPO)
    root = tmp_path / config.data_path
    distribution = root / "distribution_demand.csv"
    transmission = root / "transmission_demand.csv"
    low = distribution.rename(root / "low.csv")
    high = transmission.rename(root / "high.csv")
    for path, scale in ((low, 0.2), (high, 0.8)):
        frame = pd.read_csv(path)
        frame["demand__unitless"] = scale
        frame.to_csv(path, index=False)

    for first, second, expected in ((low, high, 0.2), (high, low, 0.8)):
        try:
            distribution.symlink_to(first)
            transmission.symlink_to(second)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Creating symbolic links requires Windows developer mode.")
            raise
        certificate = verify_data_package(root, config=config)
        assert {distribution.name, transmission.name} <= certificate["files"].keys()
        with build_episode_provider(config, purpose="training") as provider:
            batch = next(iter(provider))
            assert batch["distribution_demand"]["demand"][0, 0, 0] == pytest.approx(expected)
        distribution.unlink()
        transmission.unlink()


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
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    demand_path = destination / "profiles/demand.csv"
    demand_path.parent.mkdir()
    (destination / "demand.csv").rename(demand_path)
    manifest["groups"]["demand"]["file"] = "profiles/demand.csv"
    manifest_path.write_text(json.dumps(manifest))
    certificate = verify_data_package(destination, print_fn=lambda _: None)
    assert "profiles/demand.csv" in certificate["files"]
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

    demand_path.write_bytes(demand_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed after verification"):
        require_verified_data(destination, requirements)

    bundled_source = ROOT / "src/sageflex/examples/datasets/realistic_default"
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


@pytest.mark.parametrize(
    ("schema_change", "error_message"),
    (("wrong_unit", "invalid source units"), ("extra_signal", "invalid schema signals")),
)
def test_verify_rejects_manifest_schema_mismatch(
    tmp_path: Path, schema_change: str, error_message: str,
) -> None:
    destination = tmp_path / "profiles"
    answers = iter(("24", "15", "2", "no"))
    initialise_data_package(
        destination, input_fn=lambda _: next(answers), print_fn=lambda _: None,
    )
    verify_data_package(destination, print_fn=lambda _: None)
    certificate_path = destination / CERTIFICATE_FILENAME
    original_certificate = certificate_path.read_bytes()
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    signals = manifest["groups"]["demand"]["signals"]
    if schema_change == "wrong_unit":
        original_column = signals["demand"]
        signals["demand"] = "demand__kW"
        demand_path = destination / "demand.csv"
        demand_path.write_text(
            demand_path.read_text().replace(original_column, signals["demand"]),
        )
    else:
        signals["unvalidated"] = "unvalidated__unitless"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=error_message):
        verify_data_package(destination, print_fn=lambda _: None)
    assert certificate_path.read_bytes() == original_certificate


def test_verify_preserves_literal_ids_without_accepting_missing_signals(tmp_path):
    destination = tmp_path / "profiles"
    answers = iter(("1", "15", "1", "yes", "yes", "0", "0", "3"))
    initialise_data_package(
        destination, input_fn=lambda _: next(answers), print_fn=lambda _: None,
    )
    csv_path = destination / "agent.csv"
    header = csv_path.read_text()
    source = header + "".join(
        f"{step},{source_id},0.1,0.05\n"
        for source_id in ("NA", "NULL", "001") for step in range(4)
    )
    csv_path.write_text(source)
    certificate = verify_data_package(destination, print_fn=lambda _: None)
    assert certificate["groups"]["agent"]["source_count"] == 3

    csv_path.write_text(source.replace(",0.1,", ",NaN,", 1))
    with pytest.raises(ValueError, match="signal"):
        verify_data_package(destination, print_fn=lambda _: None)
    csv_path.write_text(source.replace(",NA,", ",,", 1))
    with pytest.raises(ValueError, match="empty"):
        verify_data_package(destination, print_fn=lambda _: None)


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
