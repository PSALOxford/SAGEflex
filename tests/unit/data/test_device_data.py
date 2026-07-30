from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sageflex.data.device_data import DEVICE_DATA_SCHEMA, load_device_data


_SIGNAL_OFFSETS = {
    "import_price": 0.0,
    "export_price": 10.0,
    "demand": 20.0,
    "solar": 30.0,
    "outdoor_temp": 40.0,
}


def _agents() -> list[dict]:
    """Return devices interleaved by type in global config order."""
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
                {"type": "heat_pump", "device_name": "heat_pump_main"},
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "gen", "device_name": "generator"},
                {"type": "battery", "device_name": "battery_main"},
                {"type": "heat_pump", "device_name": "heat_pump_main"},
            ],
        },
    ]


def _single_battery_agent() -> list[dict]:
    return [
        {
            "agent_name": "home",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
            ],
        }
    ]


def _write_device_csv(
    path: Path,
    *,
    device_type: str,
    device_values: dict[str, float],
    time_idx: tuple[int, ...] = tuple(range(8)),
) -> None:
    rows: list[dict[str, float | int | str]] = []
    for device_id, base_value in device_values.items():
        for step in time_idx:
            row: dict[str, float | int | str] = {
                "time_idx": step,
                "device_id": device_id,
            }
            for signal_name, column_name in DEVICE_DATA_SCHEMA[
                device_type
            ].items():
                row[column_name] = (
                    base_value + _SIGNAL_OFFSETS[signal_name] + step
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _mixed_device_data(tmp_path: Path) -> dict[str, dict]:
    battery_path = tmp_path / "battery.csv"
    heat_pump_path = tmp_path / "heat_pump.csv"
    gen_path = tmp_path / "gen.csv"
    _write_device_csv(
        battery_path,
        device_type="battery",
        # Assignment is lexicographic, independent of CSV row order.
        device_values={"battery_z": 200.0, "battery_a": 100.0},
    )
    _write_device_csv(
        heat_pump_path,
        device_type="heat_pump",
        device_values={"hp_z": 400.0, "hp_a": 300.0},
    )
    _write_device_csv(
        gen_path,
        device_type="gen",
        device_values={"gen_a": 500.0},
    )
    return {
        "battery": {"path": battery_path, "shared": False},
        "heat_pump": {"path": heat_pump_path, "shared": True},
        "gen": {"path": gen_path, "shared": False},
    }


def _load_single_battery(path: Path):
    return load_device_data(
        agent_configs=_single_battery_agent(),
        device_data={"battery": {"path": path, "shared": False}},
    )


def test_load_device_data_keeps_compact_profiles_and_interleaved_layouts(
    tmp_path: Path,
) -> None:
    timeline, signals, layouts, assignments = load_device_data(
        agent_configs=_agents(),
        device_data=_mixed_device_data(tmp_path),
    )

    assert timeline.dtype == np.int64
    assert timeline.shape == (8,)
    np.testing.assert_array_equal(timeline, np.arange(8, dtype=np.int64))

    assert set(signals) == {"battery", "heat_pump", "gen"}
    assert set(signals["battery"]) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
    }
    assert set(signals["heat_pump"]) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "outdoor_temp",
    }
    assert set(signals["gen"]) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
    }

    # Each leaf is compact float32 (P_type, L), not expanded to configured D.
    for type_signals in signals.values():
        for values in type_signals.values():
            assert values.dtype == np.float32
            assert values.flags.c_contiguous
            assert values.shape[1] == 8
    assert signals["battery"]["demand"].shape == (2, 8)
    assert signals["heat_pump"]["demand"].shape == (1, 8)
    assert signals["heat_pump"]["outdoor_temp"].shape == (1, 8)
    assert signals["gen"]["demand"].shape == (1, 8)
    np.testing.assert_allclose(
        signals["battery"]["demand"][:, 0],
        np.asarray([120.0, 220.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        signals["heat_pump"]["outdoor_temp"][0],
        340.0 + np.arange(8, dtype=np.float32),
    )

    # Global device order is battery, heat pump, gen, battery, heat pump.
    np.testing.assert_array_equal(
        layouts["battery"]["device_indices"],
        np.asarray([0, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        layouts["battery"]["source_indices"],
        np.asarray([0, 1], dtype=np.int32),
    )
    assert layouts["battery"]["source_ids"] == ("battery_a", "battery_z")

    np.testing.assert_array_equal(
        layouts["heat_pump"]["device_indices"],
        np.asarray([1, 4], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        layouts["heat_pump"]["source_indices"],
        np.asarray([0, 0], dtype=np.int32),
    )
    assert layouts["heat_pump"]["source_ids"] == ("hp_a",)

    assert [assignment["source_device_id"] for assignment in assignments] == [
        "battery_a",
        "hp_a",
        "gen_a",
        "battery_z",
        "hp_a",
    ]


@pytest.mark.parametrize(
    "missing_column",
    ["time_idx", "device_id", "demand__kW"],
)
def test_missing_required_column_fails(
    tmp_path: Path,
    missing_column: str,
) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_0": 1.0},
    )
    pd.read_csv(path).drop(columns=[missing_column]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing columns"):
        _load_single_battery(path)


def test_unit_bearing_column_name_is_exact(tmp_path: Path) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_0": 1.0},
    )
    frame = pd.read_csv(path).rename(columns={"demand__kW": "demand__MW"})
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="demand__kW"):
        _load_single_battery(path)


def test_sequential_data_requires_enough_device_ids(tmp_path: Path) -> None:
    data_config = _mixed_device_data(tmp_path)
    battery_path = Path(data_config["battery"]["path"])
    _write_device_csv(
        battery_path,
        device_type="battery",
        device_values={"battery_0": 1.0},
    )

    with pytest.raises(ValueError, match="requires 2 device IDs"):
        load_device_data(
            agent_configs=_agents(),
            device_data=data_config,
        )


def test_duplicate_device_time_row_fails(tmp_path: Path) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_0": 1.0},
    )
    frame = pd.read_csv(path)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(
        path,
        index=False,
    )

    with pytest.raises(ValueError, match="duplicate rows"):
        _load_single_battery(path)


def test_non_finite_signal_fails(tmp_path: Path) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_0": 1.0},
    )
    frame = pd.read_csv(path)
    frame.loc[0, "solar__kW"] = np.inf
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="NaN or infinite"):
        _load_single_battery(path)


@pytest.mark.parametrize(
    ("time_idx", "message"),
    [
        ((0, 1, 3, 4), "contiguous time_idx"),
        ((0, 1, 2.5, 3), "integer time_idx"),
    ],
)
def test_invalid_timeline_fails(
    tmp_path: Path,
    time_idx: tuple[int | float, ...],
    message: str,
) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_0": 1.0},
        time_idx=time_idx,
    )

    with pytest.raises(ValueError, match=message):
        _load_single_battery(path)


def test_different_device_type_timelines_fail(tmp_path: Path) -> None:
    data_config = _mixed_device_data(tmp_path)
    heat_pump_path = Path(data_config["heat_pump"]["path"])
    _write_device_csv(
        heat_pump_path,
        device_type="heat_pump",
        device_values={"hp_0": 3.0},
        time_idx=tuple(range(1, 9)),
    )

    with pytest.raises(ValueError, match="same time_idx"):
        load_device_data(
            agent_configs=_agents(),
            device_data=data_config,
        )


def test_different_source_timelines_within_one_type_fail(tmp_path: Path) -> None:
    path = tmp_path / "battery.csv"
    _write_device_csv(
        path,
        device_type="battery",
        device_values={"battery_a": 1.0, "battery_z": 2.0},
    )
    frame = pd.read_csv(path)
    frame.loc[frame["device_id"] == "battery_z", "time_idx"] += 1
    frame.to_csv(path, index=False)

    agents = [
        {
            "agent_name": f"home_{index}",
            "devices": [
                {"type": "battery", "device_name": "battery_main"},
            ],
        }
        for index in range(2)
    ]
    with pytest.raises(ValueError, match="different time_idx"):
        load_device_data(
            agent_configs=agents,
            device_data={"battery": {"path": path, "shared": False}},
        )


@pytest.mark.parametrize(
    ("data_config", "error_type", "message"),
    [
        (
            {"battery": {"path": "unused.csv", "shared": False, "mode": "x"}},
            ValueError,
            "exactly",
        ),
        (
            {"battery": {"path": "unused.csv", "shared": 1}},
            TypeError,
            "shared.*bool",
        ),
        (
            {"battery": {"path": "unused.csv", "shared": False}, "gen": {}},
            ValueError,
            "unused",
        ),
    ],
)
def test_device_data_config_is_strict(
    data_config: dict,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        load_device_data(
            agent_configs=_single_battery_agent(),
            device_data=data_config,
        )
