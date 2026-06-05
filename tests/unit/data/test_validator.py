"""Integration-style tests for the dataset validation framework."""

from __future__ import annotations

from importlib.resources import as_file, files
import json
import runpy
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from sageflex.data.validation import validator as validator_module

VALIDATION_RESOURCES = files("sageflex.data.validation")
TOY_DATETIME = VALIDATION_RESOURCES.joinpath("toy_data")
TOY_INDEX = VALIDATION_RESOURCES.joinpath("toy_data_index")
TOY_INVALID_ROOT = VALIDATION_RESOURCES
TOY_AGENT_CONFIG = TOY_DATETIME / "agent_config.py"


def _copy_dataset(src_dir: Any, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    with as_file(src_dir) as src_path:
        shutil.copytree(src_path, dst)
    return dst


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _default_agent_configs() -> list[dict]:
    return _load_agent_configs(TOY_AGENT_CONFIG)


def _load_agent_configs(config_path: Any) -> list[dict]:
    with as_file(config_path) as local_config_path:
        module_ns = runpy.run_path(str(local_config_path))
    config = module_ns.get("config")
    if not isinstance(config, dict) or not isinstance(config.get("agent_configs"), list):
        raise RuntimeError(
            f"{config_path} must define config['agent_configs'] as a list"
        )
    return config["agent_configs"]


validator = validator_module


def test_validator_accepts_datetime_toy_dataset(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "datetime_ok")
    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert report.ok
    assert report.summary["time_axis_type"] == "datetime"
    assert report.summary["timezone"] == "Europe/London"
    assert report.summary["total_devices"] == 2
    assert report.summary["overlap_start"] == "2026-01-01T00:00:00+00:00"


def test_validator_accepts_index_toy_dataset(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "index_ok")
    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert report.ok
    assert report.summary["time_axis_type"] == "index"
    assert report.summary["cadence"] == 1
    assert report.summary["time_range_start"] == 0
    assert report.summary["time_range_end"] == 3


def test_validator_reports_missing_signal_file(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "missing_file")
    (dataset / "solar.csv").unlink()

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Missing CSV file [solar.csv]" in e for e in report.errors)


def test_validator_reports_missing_mapped_column(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "missing_column")
    price_path = dataset / "import_price.csv"
    price_df = pd.read_csv(price_path)
    price_df = price_df.rename(columns={"import_price": "import_tariff"})
    price_df.to_csv(price_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any(
        "Missing column [import_price] in file [import_price.csv]" in e
        for e in report.errors
    )


def test_validator_reports_non_monotonic_time_per_device(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "non_monotonic")
    demand_path = dataset / "demand.csv"
    demand_df = pd.read_csv(demand_path)

    house1_idx = demand_df.index[demand_df["device_id"] == "house_1"].tolist()
    demand_df.loc[house1_idx[1], "time_idx"] = 2
    demand_df.loc[house1_idx[2], "time_idx"] = 1
    demand_df.to_csv(demand_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any(
        "Non-monotonic time in file [demand.csv] signal [demand] device [house_1]"
        in e
        for e in report.errors
    )


def test_validator_reports_negative_solar_value(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "negative_solar")
    solar_path = dataset / "solar.csv"
    solar_df = pd.read_csv(solar_path)
    solar_df.loc[0, "solar"] = -0.01
    solar_df.to_csv(solar_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any(
        "Negative value in file [solar.csv] signal [solar] column [solar]" in e
        for e in report.errors
    )


def test_validator_reports_device_set_mismatch(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "device_mismatch")
    demand_path = dataset / "demand.csv"
    demand_df = pd.read_csv(demand_path)
    demand_df = demand_df[demand_df["device_id"] == "house_1"]
    demand_df.to_csv(demand_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Inconsistent device_id set" in e for e in report.errors)


def test_validator_reports_insufficient_contiguous_overlap(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "episode_too_long")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["episode_length"] = 5
    _write_json(manifest_path, manifest)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Insufficient contiguous overlap" in e for e in report.errors)


def test_validator_manifest_schema_failure_short_circuits(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "bad_manifest")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest.pop("time_axis")
    _write_json(manifest_path, manifest)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Manifest schema error" in e for e in report.errors)


def test_validator_rejects_agent_configs_in_manifest(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "manifest_with_agent_configs")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["agent_configs"] = _default_agent_configs()
    _write_json(manifest_path, manifest)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())
    assert not report.ok
    assert any("Manifest schema error" in e for e in report.errors)


def test_validator_requires_external_agent_configs(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "missing_external_agent_configs")
    report = validator.validate_dataset(dataset, agent_configs=[])
    assert not report.ok
    assert any("requires non-empty external agent_configs" in e for e in report.errors)


def test_validator_uses_default_manifest_when_missing(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "uses_default_manifest")
    (dataset / "manifest.json").unlink()

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not any("Missing required file [manifest.json]" in e for e in report.errors)
    assert any("using fallback" in w for w in report.warnings)


def test_validator_basic_accepts_smoke_dataset():
    dataset = Path("src/sageflex/data/envs/example_2_nodes_csv")
    agent_configs = _load_agent_configs(Path("conf/ippo_hems_smoke_2node.py"))

    report = validator.validate_dataset(dataset, agent_configs=agent_configs)

    assert report.ok
    assert report.summary["total_devices"] == 2


def test_validator_basic_rejects_missing_manifest_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "missing_manifest_no_fallback")
    (dataset / "manifest.json").unlink()
    monkeypatch.setattr(validator, "DEFAULT_MANIFEST_FILE", "definitely_missing.json")

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Missing required file [manifest.json]" in e for e in report.errors)


def test_validator_basic_rejects_wrong_device_count(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "wrong_device_count")
    demand_path = dataset / "demand.csv"
    demand_df = pd.read_csv(demand_path)
    demand_df = demand_df[demand_df["device_id"] == "house_1"]
    demand_df.to_csv(demand_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Device count mismatch" in e for e in report.errors)


def test_validator_basic_rejects_non_numeric_time_values(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "bad_time_values")
    demand_path = dataset / "demand.csv"
    demand_df = pd.read_csv(demand_path)
    demand_df["time_idx"] = demand_df["time_idx"].astype(object)
    demand_df.loc[0, "time_idx"] = "bad"
    demand_df.to_csv(demand_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())

    assert not report.ok
    assert any("Time parse error" in e and "not a numeric index" in e for e in report.errors)


def test_validator_full_validate_still_runs_row_by_row_schema_checks(tmp_path: Path):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "full_validate_schema")
    for csv_name in ("import_price.csv", "export_price.csv", "demand.csv", "solar.csv"):
        csv_path = dataset / csv_name
        df = pd.read_csv(csv_path)
        df["device_id"] = df["device_id"].replace(
            {"house_1": 1.5, "house_2": 2.5}
        )
        df.to_csv(csv_path, index=False)

    basic_report = validator.validate_dataset(
        dataset, agent_configs=_default_agent_configs()
    )
    assert basic_report.ok

    full_report = validator.validate_dataset(
        dataset, agent_configs=_default_agent_configs(), full_validate=True
    )

    assert not full_report.ok
    assert any("Schema error" in e for e in full_report.errors)


def test_each_toy_dataset_has_standalone_agent_config() -> None:
    with as_file(TOY_INVALID_ROOT) as root_dir:
        for dataset in sorted(root_dir.glob("toy_data*")):
            if not dataset.is_dir():
                continue
            config_path = dataset / "agent_config.py"
            assert config_path.exists(), f"Missing standalone agent config: {config_path}"
            configs = _load_agent_configs(config_path)
            assert len(configs) > 0, f"agent_configs list is empty in {config_path}"


def test_validator_invalid_examples_fail_with_expected_reason():
    with as_file(TOY_INVALID_ROOT) as root_dir:
        invalid_dirs = sorted(root_dir.glob("toy_data_invalid_*"))
        assert invalid_dirs, "No invalid toy datasets found"

        for dataset in invalid_dirs:
            expected_path = dataset / "EXPECTED_ERROR.txt"
            assert expected_path.exists(), f"Missing EXPECTED_ERROR.txt in {dataset}"
            expected_substring = expected_path.read_text(encoding="utf-8").strip()

            report = validator.validate_dataset(
                dataset, agent_configs=_load_agent_configs(dataset / "agent_config.py")
            )

            assert not report.ok, f"{dataset.name} unexpectedly passed validation"
            assert any(
                expected_substring in err for err in report.errors
            ), f"{dataset.name} did not report expected error: {expected_substring}"


def test_validator_preprocess_resample_before_validation(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "preprocess_resample")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["episode_length"] = 8
    manifest["preprocessing"] = {
        "pipeline": [
            {
                "name": "resample_to_episode_length",
                "target_steps_per_day": 8,
                "source_steps_per_day": {
                    "import_price": 4,
                    "export_price": 4,
                    "demand": 4,
                    "solar": 4,
                    "temperature": 4,
                },
            }
        ]
    }
    _write_json(manifest_path, manifest)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())
    assert report.ok
    assert report.summary["episode_length"] == 8


def test_validator_preprocess_synthesises_demand_before_schema_checks(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "preprocess_synth_demand")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["preprocessing"] = {
        "pipeline": [
            {
                "name": "synthesize_demand_from_price_solar",
                "seed": 42,
                "randomize": True,
                "min_factor": 0.7,
                "max_factor": 1.3,
                "clip_nonnegative": True,
            }
        ]
    }
    _write_json(manifest_path, manifest)

    demand_path = dataset / "demand.csv"
    demand_df = pd.read_csv(demand_path)
    demand_df["demand"] = -1.0
    demand_df.to_csv(demand_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())
    assert report.ok


def test_validator_preprocess_pipeline_list_form(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "preprocess_pipeline_list")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["episode_length"] = 8
    manifest["preprocessing"] = {
        "pipeline": [
            {
                "name": "resample_to_episode_length",
                "target_steps_per_day": 8,
                "source_steps_per_day": {
                    "import_price": 4,
                    "export_price": 4,
                    "demand": 4,
                    "solar": 4,
                    "temperature": 4,
                },
            },
            {
                "name": "synthesize_demand_from_price_solar",
                "seed": 42,
                "randomize": True,
                "min_factor": 0.7,
                "max_factor": 1.3,
                "clip_nonnegative": True,
            },
        ]
    }
    _write_json(manifest_path, manifest)

    demand_path = dataset / "demand.csv"
    demand_df = pd.read_csv(demand_path)
    demand_df["demand"] = -1.0
    demand_df.to_csv(demand_path, index=False)

    report = validator.validate_dataset(dataset, agent_configs=_default_agent_configs())
    assert report.ok


def test_validator_preprocess_pipeline_order_is_semantic(tmp_path: Path):
    dataset_ok = _copy_dataset(TOY_INDEX, tmp_path, "pipeline_order_ok")
    manifest_ok_path = dataset_ok / "manifest.json"
    manifest_ok = _load_json(manifest_ok_path)
    manifest_ok["episode_length"] = 8
    manifest_ok["preprocessing"] = {
        "pipeline": [
            {
                "name": "resample_to_episode_length",
                "target_steps_per_day": 8,
                "source_steps_per_day": {
                    "import_price": 4,
                    "export_price": 4,
                    "solar": 4,
                    "temperature": 4,
                },
            },
            {
                "name": "synthesize_demand_from_price_solar",
                "seed": 42,
                "randomize": True,
                "min_factor": 0.7,
                "max_factor": 1.3,
                "clip_nonnegative": True,
            },
        ]
    }
    _write_json(manifest_ok_path, manifest_ok)
    report_ok = validator.validate_dataset(dataset_ok, agent_configs=_default_agent_configs())
    assert report_ok.ok

    dataset_bad = _copy_dataset(TOY_INDEX, tmp_path, "pipeline_order_bad")
    manifest_bad_path = dataset_bad / "manifest.json"
    manifest_bad = _load_json(manifest_bad_path)
    manifest_bad["episode_length"] = 8
    manifest_bad["preprocessing"] = {
        "pipeline": [
            {
                "name": "synthesize_demand_from_price_solar",
                "seed": 42,
                "randomize": True,
                "min_factor": 0.7,
                "max_factor": 1.3,
                "clip_nonnegative": True,
            },
            {
                "name": "resample_to_episode_length",
                "target_steps_per_day": 8,
                "source_steps_per_day": {
                    "import_price": 4,
                    "export_price": 4,
                    "solar": 4,
                    "temperature": 4,
                },
            },
        ]
    }
    _write_json(manifest_bad_path, manifest_bad)
    report_bad = validator.validate_dataset(
        dataset_bad, agent_configs=_default_agent_configs()
    )
    assert not report_bad.ok
    assert any("Insufficient contiguous overlap" in e for e in report_bad.errors)


def test_load_and_preprocess_dataset_uses_manifest_signals_by_default(tmp_path: Path):
    dataset = _copy_dataset(TOY_INDEX, tmp_path, "load_preprocess_manifest_default")

    manifest, signal_dfs, report = validator.load_and_preprocess_dataset(dataset)

    assert report.ok
    assert manifest is not None
    assert set(signal_dfs.keys()) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "temperature",
    }


def test_load_and_preprocess_dataset_with_agent_configs_filters_required_signals(
    tmp_path: Path,
):
    dataset = _copy_dataset(TOY_DATETIME, tmp_path, "load_preprocess_agent_filtered")
    manifest_path = dataset / "manifest.json"
    manifest = _load_json(manifest_path)
    manifest["block_contract_variant"] = "hems-block-signals"
    _write_json(manifest_path, manifest)

    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_1"},
                {"type": "gen", "device_name": "gen_1"},
            ],
        }
    ]

    manifest_out, signal_dfs, report = validator.load_and_preprocess_dataset(
        dataset,
        agent_configs=agent_configs,
    )

    assert report.ok
    assert manifest_out is not None
    assert "temperature" not in signal_dfs
    assert set(signal_dfs.keys()) == {"import_price", "export_price", "demand", "solar"}
