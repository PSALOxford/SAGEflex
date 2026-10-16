"""Contract tests for local agent/device profile schemas."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import sageflex.data.profile_source as profile_source_module
from sageflex.data.profile_cache import load_cached_profile_data
from sageflex.data.profile_schema import (
    ProfileSchema,
    ProfileSignal,
    ProfileRequirement,
    ProfileTarget,
    ResolvedProfileGroup,
    resolve_profile_plan,
)
from sageflex.data.profile_source import load_profile_data
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import verify_data_package
from sageflex.envs.device_catalog import (
    AgentSpec,
    DEVICE_SPECS,
    DeviceSpec,
    build_profile_requirements,
)
from sageflex.envs import HEMS
from sageflex.envs.tools.env_runtime import gather_profile_values


class _ExampleProfileBlock:
    """Placeholder block: this test exercises build/data locality only."""


class _CustomProfileHEMS(HEMS):
    """Module-level test environment with one replaceable profile schema."""


EXAMPLE_PROFILE_SPEC = DeviceSpec(
    type_name="example_profile_load",
    block_class=_ExampleProfileBlock,
    controllable=False,
    state_field=None,
    constraints=(),
    type_code=99,
    q_over_p=0.0,
    profile_schema=ProfileSchema(
        group="example_profile_load",
        signals=(
            ProfileSignal("availability", "unitless"),
            ProfileSignal("ambient_temp", "degC"),
        ),
    ),
)


def test_agent_spec_requires_current_meter_tariffs() -> None:
    with pytest.raises(ValueError, match="missing=.*export_price"):
        AgentSpec(
            profile_schema=ProfileSchema(
                group="agent",
                signals=(ProfileSignal("import_price", "GBP_per_kWh"),),
            )
        )


def test_agent_spec_requires_canonical_tariff_units() -> None:
    with pytest.raises(ValueError, match="GBP_per_kWh"):
        AgentSpec(
            profile_schema=ProfileSchema(
                group="agent",
                signals=(
                    ProfileSignal("import_price", "unitless"),
                    ProfileSignal("export_price", "GBP_per_kWh"),
                ),
            )
        )


def _example_agents() -> list[dict]:
    return [
        {
            "agent_name": f"home_{index}",
            "devices": [
                {"type": "battery", "device_name": "battery"},
                {
                    "type": "example_profile_load",
                    "device_name": "profile_load",
                    "rated_power_kW": float(index + 2),
                },
            ],
        }
        for index in range(2)
    ]


@pytest.mark.parametrize(
    ("field_path", "value"),
    (
        (("agent_name",), 7),
        (("agent_name",), " home_0"),
        (("devices", 0, "type"), 7),
        (("devices", 0, "type"), " battery"),
        (("devices", 0, "device_name"), 7),
        (("devices", 0, "device_name"), " battery"),
    ),
)
def test_config_identity_strings_are_not_coerced(
    field_path: tuple[object, ...],
    value: object,
) -> None:
    configs = _example_agents()
    target: object = configs[0]
    for key in field_path[:-1]:
        target = target[key]
    target[field_path[-1]] = value

    with pytest.raises((TypeError, ValueError)):
        build_profile_requirements(
            configs,
            (*DEVICE_SPECS, EXAMPLE_PROFILE_SPEC),
        )


def test_agent_config_rejects_unknown_keys() -> None:
    configs = _example_agents()
    configs[0]["agnet_name"] = "typo"

    with pytest.raises(ValueError, match="unknown keys"):
        build_profile_requirements(
            configs,
            (*DEVICE_SPECS, EXAMPLE_PROFILE_SPEC),
        )


def _example_rows() -> tuple[list[dict], list[dict]]:
    tariff_rows = []
    load_rows = []
    for source_index, source_id in enumerate(("source_b", "source_a")):
        for time_idx in range(8):
            tariff_rows.append(
                {
                    "time_idx": time_idx,
                    "agent_id": source_id,
                    "import_price__GBP_per_kWh": source_index + time_idx / 10,
                    "export_price__GBP_per_kWh": source_index + time_idx / 20,
                }
            )
            load_rows.append(
                {
                    "time_idx": time_idx,
                    "device_id": source_id,
                    "ambient_temp__degC": 10.0 + source_index + time_idx,
                    # Unitless is not synonymous with normalized. This custom
                    # signal deliberately crosses zero and declares no bounds.
                    "availability__unitless": time_idx / 10 - 0.5,
                }
            )
    return tariff_rows, load_rows


def _write_example_dataset(root: Path) -> dict[str, object]:
    tariff_rows, load_rows = _example_rows()
    pd.DataFrame(tariff_rows).to_csv(root / "agent.csv", index=False)
    pd.DataFrame(load_rows).to_csv(root / "example.csv", index=False)
    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": "local-profile-schema-example",
        "time_axis": {
            "column": "time_idx",
            "step": 1,
            "interval_seconds": 900,
        },
        "groups": {
            "agent": {
                "file": "agent.csv",
                "id_column": "agent_id",
                "signals": {
                    "export_price": "export_price__GBP_per_kWh",
                    "import_price": "import_price__GBP_per_kWh",
                },
            },
            "example_profile_load": {
                "file": "example.csv",
                "id_column": "device_id",
                # Deliberately opposite to schema order.
                "signals": {
                    "ambient_temp": "ambient_temp__degC",
                    "availability": "availability__unitless",
                },
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {
        "path": root,
        "assignment": {
            "agents": "unique",
            "devices": {"example_profile_load": "unique"},
            "network": {},
        },
        "assignment_seed": 7,
    }


def _initialise_custom_package(
    root: Path,
    spec: DeviceSpec,
    *,
    episode_count: int,
    source_count: int,
) -> tuple[Path, SimpleNamespace]:
    """Create a custom-schema package through init-data and verify-data."""
    (root / "src" / "sageflex").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'sageflex-custom-data-test'\n",
        encoding="utf-8",
    )
    _CustomProfileHEMS.device_specs = (*DEVICE_SPECS, spec)
    config = SimpleNamespace(
        data_path="profiles",
        config_source_path=str(root / "config.py"),
        environment=_CustomProfileHEMS,
        environment_options={},
    )
    answers = iter(
        (
            "1",  # episode hours
            "15",  # interval minutes
            str(episode_count),
            "yes",  # provide custom data
            "no",  # keep bundled agent tariffs
            "4",  # select only example_profile_load
            str(source_count),
        )
    )
    destination = initialise_data_package(
        config=config,
        input_fn=lambda _: next(answers),
        print_fn=lambda _: None,
    )
    return destination, config


def test_resolved_plan_uses_readonly_typed_target_vectors() -> None:
    requirements = build_profile_requirements(
        _example_agents(),
        (*DEVICE_SPECS, EXAMPLE_PROFILE_SPEC),
    )
    plan = resolve_profile_plan(
        requirements,
        source_ids_by_group={
            "agent": ("agent_a",),
            "example_profile_load": ("load_a",),
        },
        assignment_by_group={"agent": "shared", "example_profile_load": "shared"},
        assignment_seed=0,
    )

    assert plan.group_names == ("agent", "example_profile_load")
    example = plan.group("example_profile_load")
    assert example.signal_names == ("availability", "ambient_temp")
    assert example.target_indices.dtype == np.int32
    assert example.target_indices.shape == (2,)
    assert example.owner_indices.dtype == np.int32
    assert example.owner_indices.shape == (2,)
    assert example.source_rows.dtype == np.int32
    assert example.source_rows.shape == (2,)
    assert example.scales.dtype == np.float32
    assert example.scales.shape == (2,)
    np.testing.assert_array_equal(example.source_rows, [0, 0])
    np.testing.assert_array_equal(example.scales, [1.0, 1.0])
    assert not example.source_rows.flags.writeable
    assert not example.scales.flags.writeable
    with pytest.raises(ValueError):
        example.scales[0] = 10.0


def test_new_data_backed_spec_loads_from_initialized_custom_package(
    tmp_path: Path,
) -> None:
    agent_configs = _example_agents()
    requirements = build_profile_requirements(
        agent_configs,
        (*DEVICE_SPECS, EXAMPLE_PROFILE_SPEC),
    )
    dataset, config = _initialise_custom_package(
        tmp_path,
        EXAMPLE_PROFILE_SPEC,
        episode_count=2,
        source_count=2,
    )
    _, load_rows = _example_rows()
    pd.DataFrame(load_rows).to_csv(
        dataset / "example_profile_load.csv", index=False
    )
    verify_data_package(dataset, config=config, print_fn=lambda _: None)
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=requirements,
        profile_assignments={
            "path": dataset,
            "assignment": {
                "agents": "shared",
                "devices": {"example_profile_load": "unique"},
                "network": {},
            },
            "assignment_seed": 7,
        },
        episode_length=4,
        num_parallel_envs=1,
        test_fraction=0.0,
        data_storage="memory",
    )
    try:
        batch = next(iter(provider))
        assert tuple(batch) == ("agent", "example_profile_load")
        assert tuple(batch["agent"]) == ("import_price", "export_price")
        assert tuple(batch["example_profile_load"]) == (
            "availability",
            "ambient_temp",
        )
        availability = batch["example_profile_load"]["availability"]
        ambient_temp = batch["example_profile_load"]["ambient_temp"]
        assert availability.dtype == np.float32
        assert availability.shape == (1, 2, 4)
        assert ambient_temp.dtype == np.float32
        assert ambient_temp.shape == (1, 2, 4)
        assert float(availability.min()) < 0.0
    finally:
        provider.close()


def test_profile_bounds_use_stored_float32_endpoints(tmp_path: Path) -> None:
    """A decimal endpoint must bound the float32 value stored for that endpoint."""
    bounded_spec = replace(
        EXAMPLE_PROFILE_SPEC,
        profile_schema=ProfileSchema(
            group="example_profile_load",
            signals=(
                ProfileSignal(
                    "availability",
                    "unitless",
                    minimum=-0.5,
                    maximum=0.2,
                ),
                ProfileSignal("ambient_temp", "degC"),
            ),
        ),
    )
    signal = bounded_spec.profile_schema.signals[0]
    agent_configs = _example_agents()
    profiles = load_profile_data(
        agent_configs=agent_configs,
        profile_assignments=_write_example_dataset(tmp_path),
        profile_requirements=build_profile_requirements(
            agent_configs,
            (*DEVICE_SPECS, bounded_spec),
        ),
    )
    stored = profiles.signals["example_profile_load"]["availability"]

    assert signal.minimum == float(np.float32(-0.5))
    assert signal.maximum == float(np.float32(0.2))
    assert np.all(stored >= signal.minimum)
    assert np.all(stored <= signal.maximum)


@pytest.mark.parametrize(
    ("bound_name", "endpoint"),
    (("minimum", 0.1), ("maximum", -0.1)),
)
def test_decimal_bound_accepts_its_exact_csv_endpoint(
    tmp_path: Path,
    bound_name: str,
    endpoint: float,
) -> None:
    profile_assignments = _write_example_dataset(tmp_path)
    frame = pd.read_csv(tmp_path / "example.csv")
    frame["availability__unitless"] = endpoint
    frame.to_csv(tmp_path / "example.csv", index=False)
    signal = ProfileSignal(
        "availability",
        "unitless",
        **{bound_name: endpoint},
    )
    endpoint_spec = replace(
        EXAMPLE_PROFILE_SPEC,
        profile_schema=ProfileSchema(
            group="example_profile_load",
            signals=(signal, ProfileSignal("ambient_temp", "degC")),
        ),
    )
    agent_configs = _example_agents()
    profiles = load_profile_data(
        agent_configs=agent_configs,
        profile_assignments=profile_assignments,
        profile_requirements=build_profile_requirements(
            agent_configs,
            (*DEVICE_SPECS, endpoint_spec),
        ),
    )
    stored = profiles.signals["example_profile_load"]["availability"]

    if bound_name == "minimum":
        assert np.all(stored >= signal.minimum)
        assert signal.minimum <= endpoint
    else:
        assert np.all(stored <= signal.maximum)
        assert signal.maximum >= endpoint


def test_profile_bounds_must_remain_finite_in_float32() -> None:
    with pytest.raises(ValueError, match="remain finite in float32"):
        ProfileSignal("availability", "unitless", maximum=1.0e39)


def test_profile_bounds_reject_reversed_interval_before_float32_rounding() -> None:
    with pytest.raises(ValueError, match="minimum must not exceed"):
        ProfileSignal(
            "availability",
            "unitless",
            minimum=1.0e-50,
            maximum=-1.0e-50,
        )


def test_profile_scale_parameter_is_strict() -> None:
    agent_configs = _example_agents()
    del agent_configs[0]["devices"][1]["rated_power_kW"]
    scaled_spec = replace(
        EXAMPLE_PROFILE_SPEC,
        profile_schema=ProfileSchema(
            group="example_profile_load",
            signals=(ProfileSignal("availability", "unitless"),),
            scale_parameter="rated_power_kW",
        ),
    )

    with pytest.raises(ValueError, match="rated_power_kW"):
        build_profile_requirements(
            agent_configs,
            (*DEVICE_SPECS, scaled_spec),
        )


def test_profile_loading_rejects_float32_overflow_after_scaling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def configs(scale: float) -> list[dict]:
        return [
            {
                "agent_name": "home",
                "devices": [
                    {
                        "type": "example_profile_load",
                        "device_name": "profile_load",
                        "rated_power_kW": scale,
                    }
                ],
            }
        ]

    agent_configs = configs(2.0)
    scaled_spec = replace(
        EXAMPLE_PROFILE_SPEC,
        profile_schema=ProfileSchema(
            group="example_profile_load",
            signals=(ProfileSignal("availability", "unitless"),),
            scale_parameter="rated_power_kW",
        ),
    )
    dataset, config = _initialise_custom_package(
        tmp_path,
        scaled_spec,
        episode_count=1,
        source_count=1,
    )
    pd.DataFrame(
        {
            "time_idx": range(4),
            "device_id": ["load"] * 4,
            "availability__unitless": [2.0e38] * 4,
        }
    ).to_csv(dataset / "example_profile_load.csv", index=False)
    verify_data_package(dataset, config=config, print_fn=lambda _: None)

    with pytest.raises(ValueError, match="non-finite float32 values"):
        load_profile_data(
            agent_configs=agent_configs,
            profile_assignments={
                "path": dataset,
                "assignment": {
                    "agents": "shared",
                    "devices": {"example_profile_load": "shared"},
                    "network": {},
                },
                "assignment_seed": 7,
            },
            profile_requirements=build_profile_requirements(
                agent_configs,
                (*DEVICE_SPECS, scaled_spec),
            ),
        )

    # Cache hits validate from compact metadata without scanning the timeline.
    safe_configs = configs(1.0)
    profile_assignments = {
        "path": dataset,
        "assignment": {
            "agents": "shared",
            "devices": {"example_profile_load": "shared"},
            "network": {},
        },
        "assignment_seed": 7,
    }
    cached = load_cached_profile_data(
        agent_configs=safe_configs,
        profile_assignments=profile_assignments,
        profile_requirements=build_profile_requirements(
            safe_configs,
            (*DEVICE_SPECS, scaled_spec),
        ),
    )
    assert cached["cache_hit"] is False
    cache_path = cached["path"]
    for group_signals in cached["profile_data"].signals.values():
        for values in group_signals.values():
            if isinstance(values, np.memmap) and values._mmap is not None:
                values._mmap.close()

    def reject_timeline_scan(*args, **kwargs):
        del args, kwargs
        raise AssertionError("cache hits must validate from O(P) metadata")

    validate_scaled_values = profile_source_module.validate_scaled_profile_values
    monkeypatch.setattr(
        profile_source_module,
        "validate_scaled_profile_values",
        reject_timeline_scan,
    )
    cached_again = load_cached_profile_data(
        agent_configs=safe_configs,
        profile_assignments=profile_assignments,
        profile_requirements=build_profile_requirements(
            safe_configs,
            (*DEVICE_SPECS, scaled_spec),
        ),
    )
    assert cached_again["cache_hit"] is True
    for group_signals in cached_again["profile_data"].signals.values():
        for values in group_signals.values():
            if isinstance(values, np.memmap) and values._mmap is not None:
                values._mmap.close()

    monkeypatch.setattr(
        profile_source_module,
        "validate_scaled_profile_values",
        validate_scaled_values,
    )
    cache_entries_before_unsafe_load = set(cache_path.parent.iterdir())
    with pytest.raises(ValueError, match="non-finite float32 values"):
        load_cached_profile_data(
            agent_configs=agent_configs,
            profile_assignments=profile_assignments,
            profile_requirements=build_profile_requirements(
                agent_configs,
                (*DEVICE_SPECS, scaled_spec),
            ),
        )
    assert cache_path.is_dir()
    assert set(cache_path.parent.iterdir()) == cache_entries_before_unsafe_load


def test_multi_signal_schema_rejects_ambiguous_shared_scale() -> None:
    with pytest.raises(ValueError, match="exactly one signal"):
        ProfileSchema(
            group="weather_load",
            signals=(
                ProfileSignal("availability", "unitless"),
                ProfileSignal("ambient_temp", "degC"),
            ),
            scale_parameter="rated_power_kW",
        )


def test_gather_keeps_unscaled_multi_signal_values() -> None:
    requirements = build_profile_requirements(
        _example_agents(),
        (*DEVICE_SPECS, EXAMPLE_PROFILE_SPEC),
    )
    plan = resolve_profile_plan(
        requirements,
        source_ids_by_group={
            "agent": ("agent_a", "agent_b"),
            "example_profile_load": ("load_a", "load_b"),
        },
        assignment_by_group={"agent": "unique", "example_profile_load": "unique"},
        assignment_seed=0,
    )
    gathered = gather_profile_values(
        {
            "agent": {
                "import_price": np.asarray([0.1, 0.2], dtype=np.float32),
                "export_price": np.asarray([0.05, 0.1], dtype=np.float32),
            },
            "example_profile_load": {
                "availability": np.asarray([0.25, 0.75], dtype=np.float32),
                "ambient_temp": np.asarray([11.0, 17.0], dtype=np.float32),
            },
        },
        plan,
    )

    np.testing.assert_array_equal(
        gathered["example_profile_load"]["availability"],
        [0.25, 0.75],
    )
    np.testing.assert_array_equal(
        gathered["example_profile_load"]["ambient_temp"],
        [11.0, 17.0],
    )


@pytest.mark.parametrize("invalid_dtype", (np.int32, np.float64))
def test_gather_rejects_non_float32_episode_step(invalid_dtype) -> None:
    requirements = build_profile_requirements(
        _example_agents(),
        (*DEVICE_SPECS, EXAMPLE_PROFILE_SPEC),
    )
    plan = resolve_profile_plan(
        requirements,
        source_ids_by_group={
            "agent": ("agent_a", "agent_b"),
            "example_profile_load": ("load_a", "load_b"),
        },
        assignment_by_group={"agent": "unique", "example_profile_load": "unique"},
        assignment_seed=0,
    )
    episode_step = {
        "agent": {
            "import_price": np.asarray([1, 2], dtype=invalid_dtype),
            "export_price": np.asarray([0.05, 0.1], dtype=np.float32),
        },
        "example_profile_load": {
            "availability": np.asarray([0.25, 0.75], dtype=np.float32),
            "ambient_temp": np.asarray([11.0, 17.0], dtype=np.float32),
        },
    }

    with pytest.raises(ValueError, match="agent.import_price must be float32"):
        gather_profile_values(episode_step, plan)


@pytest.mark.parametrize("invalid_scale", [True, "1.0", 0.0, np.inf])
def test_profile_target_rejects_invalid_scale(invalid_scale: object) -> None:
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        ProfileTarget(
            target_index=0,
            owner_index=0,
            agent_name="home",
            device_name="load",
            scale=invalid_scale,  # type: ignore[arg-type]
        )


def test_profile_requirement_rejects_duplicate_target_indices() -> None:
    schema = ProfileSchema(
        group="load",
        signals=(ProfileSignal("power", "kW"),),
    )
    target = ProfileTarget(0, 0, "home", "load", 1.0)
    with pytest.raises(ValueError, match="duplicate target indices"):
        ProfileRequirement(schema, "device", (target, target))


def test_resolved_group_must_match_requirement_target_metadata() -> None:
    schema = ProfileSchema(
        group="load",
        signals=(ProfileSignal("power", "kW"),),
    )
    requirement = ProfileRequirement(
        schema,
        "device",
        (ProfileTarget(2, 1, "home", "load", 3.0),),
    )
    with pytest.raises(ValueError, match="target_indices must match"):
        ResolvedProfileGroup(
            requirement=requirement,
            assignment_mode="shared",
            source_ids=("source",),
            target_indices=np.asarray([3], dtype=np.int32),
            owner_indices=np.asarray([1], dtype=np.int32),
            source_rows=np.asarray([0], dtype=np.int32),
            scales=np.asarray([3.0], dtype=np.float32),
        )
