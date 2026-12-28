"""One public workflow check for reusable data authoring and verification."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex import verify_data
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


def test_verify_csv_without_a_manifest(tmp_path):
    import pandas as pd

    for name, length in (("winter", 48), ("summer", 24), ("train", 96)):
        folder = tmp_path / name
        folder.mkdir()
        pd.DataFrame({
            "time_idx": range(length), "device_id": "house",
            "demand__unitless": [0.3] * length,
        }).to_csv(folder / "demand.csv", index=False)
    reports = verify_data(tmp_path, dt=0.5, write_certificate=False)
    assert {name: r["time_axis"]["num_steps"] for name, r in reports.items()} == {
        "train": 96, "winter": 48, "summer": 24,
    }
    assert not list(tmp_path.glob("*/manifest.json"))
    assert not list(tmp_path.glob("*/verification.json"))
    saved = verify_data(tmp_path, dt=0.5)
    checked = verify_data(tmp_path)
    for name, report in reports.items():
        assert saved[name]["content_sha256"] == report["content_sha256"]
        assert checked[name]["content_sha256"] == report["content_sha256"]
        assert (tmp_path / name / CERTIFICATE_FILENAME).is_file()
    with pytest.raises(ValueError, match="dt"):
        verify_data(tmp_path, dt=0.25)
    manifest = tmp_path / "winter/manifest.json"
    document = json.loads(manifest.read_text())
    document["time_axis"]["interval_seconds"] = 900
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="winter.*dt"):
        verify_data(tmp_path)


def test_verification_requires_train_before_certifying_evaluation_folders(tmp_path):
    (tmp_path / "test").mkdir()
    with pytest.raises(FileNotFoundError, match="train"):
        verify_data(tmp_path, dt=1.0)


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


def test_verify_and_stale_certificate_boundary(tmp_path: Path, create_verified_data_package) -> None:
    destination = create_verified_data_package(tmp_path / "profiles", episode_count=2)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    demand_path = destination / "profiles/demand.csv"
    demand_path.parent.mkdir()
    (destination / "demand.csv").rename(demand_path)
    manifest["groups"]["demand"]["file"] = "profiles/demand.csv"
    manifest_path.write_text(json.dumps(manifest))
    certificate = verify_data_package(destination, print_fn=lambda _: None)
    assert "profiles/demand.csv" in certificate["files"]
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
    with pytest.raises(FileNotFoundError, match="has not been verified"):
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


@pytest.mark.parametrize(
    ("schema_change", "error_message"),
    (("wrong_unit", "invalid source units"), ("extra_signal", "invalid schema signals")),
)
def test_verify_rejects_manifest_schema_mismatch(
    tmp_path: Path, schema_change: str, error_message: str, create_verified_data_package,
) -> None:
    destination = create_verified_data_package(tmp_path / "profiles", episode_count=2)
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
    destination = tmp_path / "train"
    destination.mkdir()
    csv_path = destination / "agent.csv"
    header = "time_idx,agent_id,import_price__GBP_per_kWh,export_price__GBP_per_kWh\n"
    source = header + "".join(
        f"{step},{source_id},0.1,0.05\n"
        for source_id in ("NA", "NULL", "001") for step in range(4)
    )
    csv_path.write_text(source)
    certificate = verify_data(tmp_path, dt=0.25)["train"]
    assert certificate["groups"]["agent"]["source_count"] == 3

    csv_path.write_text(source.replace(",0.1,", ",NaN,", 1))
    with pytest.raises(ValueError, match="signal"):
        verify_data_package(destination, print_fn=lambda _: None)
    csv_path.write_text(source.replace(",NA,", ",,", 1))
    with pytest.raises(ValueError, match="empty"):
        verify_data_package(destination, print_fn=lambda _: None)
