"""TDD specification tests for the block-aware data loading/validation framework.

These tests encode target behavior for the next implementation phases.
They are marked xfail because the current validator/provider path is still v0.1/global-signal oriented.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from sageflex.data.dependencies import resolve_block_signal_requirements
from sageflex.data.providers import InMemoryEpisodeProvider

REPO_ROOT = Path(__file__).resolve().parents[3]
VALIDATOR_PATH = REPO_ROOT / "src/sageflex/data/validation/validator.py"
TOY_DATETIME = REPO_ROOT / "src/sageflex/data/validation/toy_data"


def _load_validator_module():
    spec = importlib.util.spec_from_file_location("sageflex_data_validator", VALIDATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load validator module spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _copy_dataset(src_dir: Path, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    shutil.copytree(src_dir, dst)
    return dst


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _base_signal_units() -> dict[str, str]:
    return {
        "import_price": "gbp_per_kwh",
        "export_price": "gbp_per_kwh",
        "demand": "kw",
        "solar": "kw",
        "outdoor_temp": "celsius",
    }


def _battery_gen_agent_configs() -> list[dict]:
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_1"},
                {"type": "gen", "device_name": "gen_1"},
            ],
        }
    ]


def _battery_hp_agent_configs() -> list[dict]:
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_1"},
                {"type": "heat_pump", "device_name": "hp_1"},
            ],
        }
    ]


validator = _load_validator_module()


@pytest.mark.xfail(
    strict=True,
    reason="Manifest v0.1 schema does not yet require block_contract_version/signal_units.",
)
def test_manifest_schema_requires_block_contract_metadata(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "missing_contract_metadata")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)

    # Target behavior: these fields are required by the new schema.
    manifest.pop("block_contract_version", None)
    manifest.pop("signal_units", None)
    _write_json(manifest_path, manifest)

    report = validator.validate_dataset(dataset)
    assert not report.ok
    assert any("block_contract_version" in err for err in report.errors)
    assert any("signal_units" in err for err in report.errors)


@pytest.mark.xfail(
    strict=True,
    reason="Validator still enforces global temperature presence instead of block-aware requirements.",
)
def test_block_aware_validation_allows_missing_temperature_for_non_hp_devices(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "no_hp_missing_temperature")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)

    manifest["block_contract_version"] = "hems-block-signals-v1"
    manifest["signal_units"] = _base_signal_units()
    manifest["agent_configs"] = _battery_gen_agent_configs()
    manifest["files"].pop("temperature", None)
    manifest["signal_mappings"].pop("temperature", None)
    _write_json(manifest_path, manifest)

    (dataset / "temperature.csv").unlink(missing_ok=True)

    # Target behavior: should pass because no device requires outdoor_temp.
    report = validator.validate_dataset(dataset)
    assert report.ok


@pytest.mark.xfail(
    strict=True,
    reason="Validator does not yet derive required signals from block contracts + agent_configs.",
)
def test_block_aware_validation_requires_temperature_for_heat_pumps(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "hp_missing_temperature")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)

    manifest["block_contract_version"] = "hems-block-signals-v1"
    manifest["signal_units"] = _base_signal_units()
    manifest["agent_configs"] = _battery_hp_agent_configs()
    manifest["files"].pop("temperature", None)
    manifest["signal_mappings"].pop("temperature", None)
    _write_json(manifest_path, manifest)

    (dataset / "temperature.csv").unlink(missing_ok=True)

    report = validator.validate_dataset(dataset)
    assert not report.ok
    assert any(
        "required signal [outdoor_temp]" in err and "heat_pump" in err
        for err in report.errors
    )


@pytest.mark.xfail(
    strict=True,
    reason="Overlap checks are still global-signal based, not required-subset based.",
)
def test_overlap_checks_ignore_non_required_temperature_signal(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "no_hp_temperature_out_of_overlap")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["block_contract_version"] = "hems-block-signals-v1"
    manifest["signal_units"] = _base_signal_units()
    manifest["agent_configs"] = _battery_gen_agent_configs()
    _write_json(manifest_path, manifest)

    temp_path = dataset / "temperature.csv"
    temp_df = pd.read_csv(temp_path)
    temp_df["timestamp"] = pd.to_datetime(temp_df["timestamp"]) + pd.Timedelta(days=7)
    temp_df["timestamp"] = temp_df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    temp_df.to_csv(temp_path, index=False)

    # Target behavior: should still pass because no device requires outdoor_temp.
    report = validator.validate_dataset(dataset)
    assert report.ok


@pytest.mark.xfail(
    strict=True,
    reason="Provider does not yet expose requirement-mask API.",
)
def test_provider_exposes_required_signal_device_mask_api():
    req = resolve_block_signal_requirements(_battery_hp_agent_configs())
    provider = InMemoryEpisodeProvider(num_devices=2, episode_length=4, data_size=2)

    # Target behavior: provider exposes an explicit mask-building helper.
    mask = provider.build_required_signal_device_mask(req)
    assert set(mask) == {"import_price", "export_price", "demand", "solar", "outdoor_temp"}
    assert tuple(mask["outdoor_temp"].tolist()) == (False, True)
