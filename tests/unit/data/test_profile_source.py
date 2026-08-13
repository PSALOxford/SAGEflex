"""Tests for strict manifest-backed compact profile source loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sageflex.data.profile_source import load_profile_data
from sageflex.envs.device_catalog import build_profile_requirements


GROUP_COLUMNS = {
    "agent": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh",
    },
    "demand": {"demand": "demand__unitless"},
    "solar": {"solar": "solar__unitless"},
    "heat_pump": {"outdoor_temp": "outdoor_temp__degC"},
}
GROUP_ID_COLUMNS = {
    "agent": "agent_id",
    "demand": "device_id",
    "solar": "device_id",
    "heat_pump": "device_id",
}
SIGNAL_OFFSETS = {
    "import_price": 0.0,
    "export_price": 10.0,
    "demand": 20.0,
    "solar": 30.0,
    "outdoor_temp": 40.0,
}


def _agents() -> list[dict]:
    """Return data-backed and static devices interleaved in global order."""
    return [
        {
            "agent_name": "home_0",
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
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "gen", "device_name": "generator"},
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 5.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar",
                    "peak_power_kW": 2.0,
                },
                {"type": "battery", "device_name": "battery"},
                {"type": "heat_pump", "device_name": "heat_pump"},
            ],
        },
    ]


def _requirements(agent_configs: list[dict] | None = None):
    return build_profile_requirements(agent_configs or _agents())


def _write_profile_csv(
    path: Path,
    *,
    id_column: str,
    schema: dict[str, str],
    source_values: dict[str, float],
    timeline: tuple[int | float, ...] = tuple(range(8)),
) -> None:
    rows: list[dict[str, float | int | str]] = []
    for source_id, base_value in source_values.items():
        for time_value in timeline:
            row: dict[str, float | int | str] = {
                "time_idx": time_value,
                id_column: source_id,
            }
            for signal_name, column_name in schema.items():
                value = (
                    base_value + SIGNAL_OFFSETS[signal_name] + float(time_value)
                )
                if signal_name in {"demand", "solar"}:
                    value /= 1000.0
                row[column_name] = value
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_manifest(
    root: Path,
    *,
    groups: dict[str, dict[str, str]] | None = None,
    time_step: int = 1,
) -> dict:
    group_columns = groups or GROUP_COLUMNS
    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": "test-profiles",
        "time_axis": {
            "column": "time_idx",
            "step": time_step,
            "interval_seconds": 900,
        },
        "groups": {
            group_name: {
                "file": f"{group_name}.csv",
                "id_column": GROUP_ID_COLUMNS[group_name],
                "signals": schema,
            }
            for group_name, schema in group_columns.items()
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return manifest


def _write_dataset(tmp_path: Path) -> dict[str, object]:
    # Source assignment is lexicographic, independent of CSV row order.
    source_values = {
        "agent": {"tariff_z": 200.0, "tariff_a": 100.0},
        "demand": {"demand_z": 400.0, "demand_a": 300.0},
        "solar": {"solar_z": 150.0, "solar_a": 50.0},
        "heat_pump": {"hp_z": -20.0, "hp_a": -30.0},
    }
    for group_name, schema in GROUP_COLUMNS.items():
        _write_profile_csv(
            tmp_path / f"{group_name}.csv",
            id_column=GROUP_ID_COLUMNS[group_name],
            schema=schema,
            source_values=source_values[group_name],
        )
    _write_manifest(tmp_path)
    return {
        "path": tmp_path,
        "assignment": {
            "agents": "unique",
            "devices": {
                "demand": "unique",
                "solar": "shared",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 7,
    }


def _load_mixed(tmp_path: Path):
    return load_profile_data(
        agent_configs=_agents(),
        profile_assignments=_write_dataset(tmp_path),
        profile_requirements=_requirements(),
    )


def test_load_profile_data_keeps_compact_groups_and_static_layouts(
    tmp_path: Path,
) -> None:
    (
        timeline,
        signals,
        profile_plan,
        agent_layout,
        device_layouts,
        assignments,
        num_devices,
    ) = _load_mixed(tmp_path)

    assert timeline.dtype == np.int64
    assert timeline.shape == (8,)
    assert profile_plan.group_names == (
        "agent",
        "demand",
        "solar",
        "heat_pump",
    )
    np.testing.assert_array_equal(timeline, np.arange(8, dtype=np.int64))
    expected_shapes = {
        ("agent", "import_price"): (2, 8),
        ("agent", "export_price"): (2, 8),
        ("demand", "demand"): (2, 8),
        ("solar", "solar"): (1, 8),
        ("heat_pump", "outdoor_temp"): (1, 8),
    }
    for (group_name, signal_name), expected_shape in expected_shapes.items():
        values = signals[group_name][signal_name]
        assert values.dtype == np.float32
        assert values.shape == expected_shape
        assert values.flags.c_contiguous

    np.testing.assert_allclose(
        signals["agent"]["import_price"][:, 0],
        np.asarray([100.0, 200.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        signals["demand"]["demand"][:, 0],
        np.asarray([0.32, 0.42], dtype=np.float32),
    )
    np.testing.assert_allclose(
        signals["solar"]["solar"][0],
        0.08 + np.arange(8, dtype=np.float32) / 1000.0,
    )

    np.testing.assert_array_equal(
        agent_layout["source_indices"],
        np.asarray([0, 1], dtype=np.int32),
    )
    assert agent_layout["source_ids"] == ("tariff_a", "tariff_z")
    assert num_devices == 9
    assert set(device_layouts) == {"demand", "solar", "heat_pump"}
    np.testing.assert_array_equal(
        device_layouts["demand"]["device_indices"],
        np.asarray([1, 5], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        device_layouts["demand"]["agent_indices"],
        np.asarray([0, 1], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        device_layouts["demand"]["profile_scales"],
        np.asarray([4.0, 5.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        device_layouts["solar"]["source_indices"],
        np.asarray([0, 0], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        device_layouts["solar"]["profile_scales"],
        np.asarray([3.0, 2.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        device_layouts["heat_pump"]["device_indices"],
        np.asarray([3, 8], dtype=np.int32),
    )
    assert [assignment["source_id"] for assignment in assignments] == [
        "tariff_a",
        "tariff_z",
        "demand_a",
        "demand_z",
        "solar_a",
        "solar_a",
        "hp_a",
        "hp_a",
    ]
    assert not any(
        assignment.get("device_type") in {"battery", "gen"}
        for assignment in assignments
    )


def test_shared_group_uses_one_compact_source(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    profile_assignments["assignment"]["agents"] = "shared"

    _, signals, _, agent_layout, _, assignments, _ = load_profile_data(
        agent_configs=_agents(),
        profile_assignments=profile_assignments,
        profile_requirements=_requirements(),
    )

    assert signals["agent"]["import_price"].shape == (1, 8)
    assert agent_layout["source_ids"] == ("tariff_a",)
    np.testing.assert_array_equal(
        agent_layout["source_indices"],
        np.asarray([0, 0], dtype=np.int32),
    )
    assert [assignment["source_id"] for assignment in assignments[:2]] == [
        "tariff_a",
        "tariff_a",
    ]


def test_lexical_source_ids_preserve_leading_zeros(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    _write_profile_csv(
        tmp_path / "demand.csv",
        id_column="device_id",
        schema=GROUP_COLUMNS["demand"],
        source_values={"001": 300.0, "1": 400.0},
    )

    _, signals, plan, _, device_layouts, _, _ = load_profile_data(
        agent_configs=_agents(),
        profile_assignments=profile_assignments,
        profile_requirements=_requirements(),
    )

    assert plan.group("demand").source_ids == ("001", "1")
    assert device_layouts["demand"]["source_ids"] == ("001", "1")
    assert signals["demand"]["demand"].shape == (2, 8)


def test_manifest_can_map_problem_specific_column_names(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["groups"]["demand"]["signals"]["demand"] = "household_load__unitless"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    demand_path = tmp_path / "demand.csv"
    frame = pd.read_csv(demand_path).rename(
        columns={"demand__unitless": "household_load__unitless"}
    )
    frame.to_csv(demand_path, index=False)

    _, signals, *_ = load_profile_data(
        agent_configs=_agents(),
        profile_assignments=profile_assignments,
        profile_requirements=_requirements(),
    )

    assert signals["demand"]["demand"].shape == (2, 8)


def test_manifest_rejects_wrong_runtime_unit(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["groups"]["demand"]["signals"]["demand"] = "household_load__W"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid source units"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


def test_manifest_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_text = manifest_path.read_text(encoding="utf-8").replace(
        '"schema_version": "0.3.0",',
        '"schema_version": "0.3.0", "schema_version": "0.3.0",',
        1,
    )
    manifest_path.write_text(manifest_text, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


def test_manifest_is_required(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments={
                "path": tmp_path,
                "assignment": {
                    "agents": "unique",
                    "devices": {
                        "demand": "unique",
                        "solar": "unique",
                        "heat_pump": "unique",
                    },
                    "network": {},
                },
                "assignment_seed": 7,
            },
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("schema_version", "schema_version must be"),
        ("invalid_interval", "interval_seconds must be a positive integer"),
        ("unknown_key", "invalid keys"),
        ("absolute_file", "must be relative"),
        ("duplicate_column", "same CSV column"),
        ("missing_unit", "<feature>__<unit>"),
        ("reused_id_column", "distinct time, ID, and signal columns"),
    ],
)
def test_manifest_contract_is_strict(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "schema_version":
        manifest["schema_version"] = "0.2.0"
    elif mutation == "invalid_interval":
        manifest["time_axis"]["interval_seconds"] = 0
    elif mutation == "unknown_key":
        manifest["preprocessing"] = []
    elif mutation == "absolute_file":
        manifest["groups"]["agent"]["file"] = str(
            (tmp_path / "agent.csv").resolve()
        )
    elif mutation == "duplicate_column":
        manifest["groups"]["agent"]["signals"]["export_price"] = (
            "import_price__GBP_per_kWh"
        )
    elif mutation == "missing_unit":
        manifest["groups"]["agent"]["signals"]["import_price"] = "import_price"
    else:
        manifest["groups"]["agent"]["id_column"] = "import_price__GBP_per_kWh"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_group", "missing required groups"),
        ("missing_signal", "signals must be a non-empty dict"),
        ("extra_signal", "unknown=.*other"),
    ],
)
def test_manifest_must_match_runtime_signal_contract(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "missing_group":
        del manifest["groups"]["demand"]
    elif mutation == "missing_signal":
        del manifest["groups"]["demand"]["signals"]["demand"]
    else:
        manifest["groups"]["demand"]["signals"]["other"] = "other__kW"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


def test_missing_manifest_declared_column_fails(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    demand_path = tmp_path / "demand.csv"
    pd.read_csv(demand_path).drop(columns=["demand__unitless"]).to_csv(
        demand_path,
        index=False,
    )

    with pytest.raises(ValueError, match="demand__unitless"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


def test_duplicate_csv_header_fails(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    demand_path = tmp_path / "demand.csv"
    frame = pd.read_csv(demand_path)
    frame["duplicate"] = frame["demand__unitless"]
    frame.to_csv(demand_path, index=False)
    csv_text = demand_path.read_text(encoding="utf-8").replace(
        ",duplicate\n",
        ",demand__unitless\n",
        1,
    )
    demand_path.write_text(csv_text, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate CSV columns"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize(
    ("group_name", "message"),
    [
        ("agent", "requires 2 IDs"),
        ("demand", "requires 2 IDs"),
    ],
)
def test_non_shared_group_requires_enough_source_ids(
    tmp_path: Path,
    group_name: str,
    message: str,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    _write_profile_csv(
        tmp_path / f"{group_name}.csv",
        id_column=GROUP_ID_COLUMNS[group_name],
        schema=GROUP_COLUMNS[group_name],
        source_values={"source_0": 1.0},
    )

    with pytest.raises(ValueError, match=message):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize("group_name", ["agent", "demand"])
def test_duplicate_source_time_row_fails(
    tmp_path: Path,
    group_name: str,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    path = tmp_path / f"{group_name}.csv"
    frame = pd.read_csv(path)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(
        path,
        index=False,
    )

    with pytest.raises(ValueError, match="duplicate rows"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


def test_non_finite_signal_fails(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    solar_path = tmp_path / "solar.csv"
    frame = pd.read_csv(solar_path)
    frame.loc[0, "solar__unitless"] = np.inf
    frame.to_csv(solar_path, index=False)

    with pytest.raises(ValueError, match="NaN or infinite"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize("invalid_value", [-0.01, -1e-50, 1.00000001, 1.01])
def test_schema_bounded_signal_rejects_out_of_range_values(
    tmp_path: Path,
    invalid_value: float,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    demand_path = tmp_path / "demand.csv"
    frame = pd.read_csv(demand_path)
    frame.loc[0, "demand__unitless"] = invalid_value
    frame.to_csv(demand_path, index=False)

    with pytest.raises(ValueError, match=r"demand\.demand.*(greater|less)"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize(
    "peak_power",
    [None, 0.0, -1.0, 1e-50, 1e39, np.inf, True],
)
def test_passive_device_requires_positive_peak_power(
    tmp_path: Path,
    peak_power: float | bool | None,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    agent_configs = _agents()
    demand_config = agent_configs[0]["devices"][1]
    if peak_power is None:
        del demand_config["peak_power_kW"]
    else:
        demand_config["peak_power_kW"] = peak_power

    with pytest.raises(ValueError, match="peak_power_kW"):
        load_profile_data(
            agent_configs=agent_configs,
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(agent_configs),
        )


def test_manifest_time_step_controls_timeline_validation(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    timeline = tuple(range(0, 120, 15))
    source_values = {
        "agent": {"tariff_a": 100.0, "tariff_z": 200.0},
        "demand": {"demand_a": 300.0, "demand_z": 400.0},
        "solar": {"solar_a": 50.0, "solar_z": 150.0},
        "heat_pump": {"hp_a": -60.0, "hp_z": -50.0},
    }
    for group_name, schema in GROUP_COLUMNS.items():
        _write_profile_csv(
            tmp_path / f"{group_name}.csv",
            id_column=GROUP_ID_COLUMNS[group_name],
            schema=schema,
            source_values=source_values[group_name],
            timeline=timeline,
        )
    _write_manifest(tmp_path, time_step=15)

    loaded_timeline, *_ = load_profile_data(
        agent_configs=_agents(),
        profile_assignments=profile_assignments,
        profile_requirements=_requirements(),
    )

    np.testing.assert_array_equal(
        loaded_timeline,
        np.asarray(timeline, dtype=np.int64),
    )


def test_group_timeline_must_match_agent_timeline(tmp_path: Path) -> None:
    profile_assignments = _write_dataset(tmp_path)
    _write_profile_csv(
        tmp_path / "heat_pump.csv",
        id_column="device_id",
        schema=GROUP_COLUMNS["heat_pump"],
        source_values={"hp_0": 1.0},
        timeline=tuple(range(1, 9)),
    )

    with pytest.raises(ValueError, match="share the agent timeline"):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )


@pytest.mark.parametrize(
    ("mutation", "error_type", "message"),
    [
        ("extra_key", ValueError, "invalid keys"),
        ("missing_group", ValueError, "missing=.*solar"),
        ("unused_group", ValueError, "unused=.*battery"),
        ("invalid_mode", ValueError, "must be one of"),
    ],
)
def test_profile_config_is_strict(
    tmp_path: Path,
    mutation: str,
    error_type: type[Exception],
    message: str,
) -> None:
    profile_assignments = _write_dataset(tmp_path)
    if mutation == "extra_key":
        profile_assignments["mode"] = "unused"
    elif mutation == "missing_group":
        del profile_assignments["assignment"]["devices"]["solar"]
    elif mutation == "unused_group":
        profile_assignments["assignment"]["devices"]["battery"] = "shared"
    else:
        profile_assignments["assignment"]["devices"]["demand"] = "sometimes"

    with pytest.raises(error_type, match=message):
        load_profile_data(
            agent_configs=_agents(),
            profile_assignments=profile_assignments,
            profile_requirements=_requirements(),
        )
