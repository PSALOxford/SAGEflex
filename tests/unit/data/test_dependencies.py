"""Unit tests for block-aware signal dependency resolution."""

from __future__ import annotations

import pytest

from sageflex.data.dependencies import (
    CANONICAL_SIGNALS,
    DEFAULT_CONTRACT_VARIANT,
    BlockSignalContract,
    BlockSignalContractSet,
    RegistryBlockSignalContractProvider,
    get_contract_set_for_variant,
    list_contract_set_variants,
    resolve_block_signal_requirements,
    resolve_block_signal_requirements_for_contract,
)


def test_contract_registry_exposes_default_variant():
    variants = list_contract_set_variants()
    assert DEFAULT_CONTRACT_VARIANT in variants
    assert variants == tuple(sorted(variants))


def test_registry_provider_implements_protocol_surface():
    provider = RegistryBlockSignalContractProvider()
    variants = provider.list_contract_set_variants()

    assert variants == list_contract_set_variants()
    assert (
        provider.get_contract_set_for_variant(DEFAULT_CONTRACT_VARIANT).variant
        == DEFAULT_CONTRACT_VARIANT
    )


def test_default_contract_has_expected_required_signals():
    contract_set = get_contract_set_for_variant()

    assert set(contract_set.contracts["battery"].required_signals) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
    }
    assert set(contract_set.contracts["gen"].required_signals) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
    }
    assert set(contract_set.contracts["heat_pump"].required_signals) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
        "outdoor_temp",
    }


def test_get_contract_set_for_variant_returns_defensive_copy():
    contract_a = get_contract_set_for_variant()
    contract_b = get_contract_set_for_variant()

    assert contract_a is not contract_b
    assert contract_a.contracts is not contract_b.contracts
    assert contract_a.contracts["battery"] is not contract_b.contracts["battery"]


def test_get_contract_set_for_variant_mutation_does_not_affect_registry_state():
    contract = get_contract_set_for_variant()
    contract.contracts["battery"] = BlockSignalContract(
        block_type="battery",
        required_signals=("import_price",),
    )

    fresh = get_contract_set_for_variant()
    assert set(fresh.contracts["battery"].required_signals) == {
        "import_price",
        "export_price",
        "demand",
        "solar",
    }


def test_get_contract_set_for_variant_unknown_value_lists_supported_variants():
    with pytest.raises(ValueError, match="Supported variants"):
        get_contract_set_for_variant("unknown-variant")


def test_resolver_battery_gen_mix_does_not_require_outdoor_temperature():
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_1"},
                {"type": "gen", "device_name": "gen_1"},
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "battery", "device_name": "bat_2"},
            ],
        },
    ]

    resolved = resolve_block_signal_requirements(agent_configs)

    assert len(resolved.devices) == 3
    assert resolved.required_devices_by_signal["outdoor_temp"] == frozenset()
    assert resolved.required_devices_by_signal["import_price"] == frozenset({0, 1, 2})
    assert resolved.required_devices_by_signal["export_price"] == frozenset({0, 1, 2})
    assert resolved.required_devices_by_signal["demand"] == frozenset({0, 1, 2})
    assert resolved.required_devices_by_signal["solar"] == frozenset({0, 1, 2})


def test_resolver_heat_pump_requires_outdoor_temperature_for_hp_only():
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_1"},
                {"type": "heat_pump", "device_name": "hp_1"},
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                {"type": "heat_pump", "device_name": "hp_2"},
                {"type": "gen", "device_name": "gen_1"},
            ],
        },
    ]

    resolved = resolve_block_signal_requirements(agent_configs)

    # Flattened device order:
    # 0: battery, 1: heat_pump, 2: heat_pump, 3: gen
    assert resolved.required_devices_by_signal["outdoor_temp"] == frozenset({1, 2})
    assert "outdoor_temp" not in resolved.required_signals_by_device[0]
    assert "outdoor_temp" in resolved.required_signals_by_device[1]
    assert "outdoor_temp" in resolved.required_signals_by_device[2]
    assert "outdoor_temp" not in resolved.required_signals_by_device[3]


def test_resolver_unsupported_device_type_raises():
    with pytest.raises(ValueError, match="Unsupported device type"):
        resolve_block_signal_requirements(
            [
                {
                    "agent_name": "home_0",
                    "devices": [{"type": "ev_charger", "device_name": "ev_1"}],
                }
            ]
        )


def test_resolver_rejects_heatpump_alias_without_underscore():
    with pytest.raises(ValueError, match="Unsupported device type"):
        resolve_block_signal_requirements(
            [
                {
                    "agent_name": "home_0",
                    "devices": [{"type": "heatpump", "device_name": "hp_1"}],
                }
            ]
        )


def test_partial_contract_set_is_allowed_for_used_block_types():
    contract_set = BlockSignalContractSet(
        variant="test-v1",
        contracts={
            "battery": BlockSignalContract(
                block_type="battery",
                required_signals=("import_price", "demand"),
            )
        },
    )
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [{"type": "battery", "device_name": "bat_1"}],
        }
    ]

    resolved = resolve_block_signal_requirements_for_contract(
        agent_configs, contract_set
    )

    assert resolved.contract_variant == "test-v1"
    assert resolved.required_signals_by_device[0] == frozenset(
        {"import_price", "demand"}
    )


def test_resolver_errors_when_used_block_type_missing_from_contract_set():
    contract_set = BlockSignalContractSet(
        variant="test-v1",
        contracts={
            "battery": BlockSignalContract(
                block_type="battery",
                required_signals=("import_price", "demand"),
            )
        },
    )
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [{"type": "gen", "device_name": "gen_1"}],
        }
    ]

    with pytest.raises(ValueError, match="does not define signal requirements"):
        resolve_block_signal_requirements_for_contract(agent_configs, contract_set)


def test_contract_shape_rejects_unknown_block_type_key():
    contract_set = BlockSignalContractSet(
        variant="test-v1",
        contracts={
            "ev_charger": BlockSignalContract(
                block_type="ev_charger",
                required_signals=("import_price",),
            )
        },
    )

    with pytest.raises(ValueError, match="unknown block types"):
        resolve_block_signal_requirements_for_contract(
            [
                {
                    "agent_name": "home_0",
                    "devices": [{"type": "battery", "device_name": "bat_0"}],
                }
            ],
            contract_set,
        )


def test_contract_shape_rejects_mismatched_contract_key_and_block_type():
    contract_set = BlockSignalContractSet(
        variant="test-v1",
        contracts={
            "battery": BlockSignalContract(
                block_type="gen",
                required_signals=("import_price",),
            )
        },
    )

    with pytest.raises(ValueError, match="mismatched block_type"):
        resolve_block_signal_requirements_for_contract(
            [
                {
                    "agent_name": "home_0",
                    "devices": [{"type": "battery", "device_name": "bat_0"}],
                }
            ],
            contract_set,
        )


def test_contract_shape_rejects_unknown_signal_name():
    contract_set = BlockSignalContractSet(
        variant="test-v1",
        contracts={
            "battery": BlockSignalContract(
                block_type="battery",
                required_signals=("import_price", "mystery_signal"),
            )
        },
    )

    with pytest.raises(ValueError, match="unknown signals"):
        resolve_block_signal_requirements_for_contract(
            [
                {
                    "agent_name": "home_0",
                    "devices": [{"type": "battery", "device_name": "bat_0"}],
                }
            ],
            contract_set,
        )


def test_resolver_output_includes_all_canonical_signals_as_keys():
    resolved = resolve_block_signal_requirements(
        [
            {
                "agent_name": "home_0",
                "devices": [{"type": "battery", "device_name": "bat_0"}],
            }
        ]
    )

    assert set(resolved.required_devices_by_signal) == set(CANONICAL_SIGNALS)


def test_resolver_auto_names_start_at_zero_and_reset_per_agent():
    with pytest.warns(UserWarning) as record:
        resolved = resolve_block_signal_requirements(
            [
                {
                    "devices": [
                        {"type": "battery"},
                        {"type": "battery"},
                        {"type": "gen"},
                    ]
                },
                {
                    "devices": [
                        {"type": "battery"},
                        {"type": "heat_pump"},
                    ]
                },
            ]
        )

    assert [d.agent_name for d in resolved.devices] == [
        "agent_0",
        "agent_0",
        "agent_0",
        "agent_1",
        "agent_1",
    ]
    assert [d.device_name for d in resolved.devices] == [
        "battery_0",
        "battery_1",
        "gen_0",
        "battery_0",
        "heat_pump_0",
    ]
    assert len(record) == 7
    assert "missing agent_name" in str(record[0].message)
    assert "missing device_name" in str(record[1].message)


def test_resolver_empty_names_warn_and_fallback_to_defaults():
    with pytest.warns(UserWarning) as record:
        resolved = resolve_block_signal_requirements(
            [
                {
                    "agent_name": "   ",
                    "devices": [
                        {"type": "battery", "device_name": "   "},
                        {"type": "gen", "device_name": "gen_named"},
                    ],
                }
            ]
        )

    assert [d.agent_name for d in resolved.devices] == ["agent_0", "agent_0"]
    assert [d.device_name for d in resolved.devices] == ["battery_0", "gen_named"]
    assert len(record) == 2
    assert "empty agent_name" in str(record[0].message)
    assert "empty device_name" in str(record[1].message)


def test_resolver_explicit_contract_variant_selects_provider_contract():
    provider = RegistryBlockSignalContractProvider(
        registry={
            "cfg-v1": BlockSignalContractSet(
                variant="cfg-v1",
                contracts={
                    "battery": BlockSignalContract(
                        block_type="battery",
                        required_signals=("import_price",),
                    )
                },
            )
        }
    )
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [{"type": "battery", "device_name": "bat_0"}],
        }
    ]
    resolved = resolve_block_signal_requirements(
        agent_configs,
        contract_variant="cfg-v1",
        provider=provider,
    )

    assert resolved.contract_variant == "cfg-v1"
    assert resolved.required_signals_by_device[0] == frozenset({"import_price"})


def test_resolver_explicit_contract_variant_can_be_switched():
    provider = RegistryBlockSignalContractProvider(
        registry={
            "cfg-v1": BlockSignalContractSet(
                variant="cfg-v1",
                contracts={
                    "battery": BlockSignalContract(
                        block_type="battery",
                        required_signals=("import_price",),
                    )
                },
            ),
            "cfg-v2": BlockSignalContractSet(
                variant="cfg-v2",
                contracts={
                    "battery": BlockSignalContract(
                        block_type="battery",
                        required_signals=("import_price", "solar"),
                    )
                },
            ),
        }
    )
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [{"type": "battery", "device_name": "bat_0"}],
        }
    ]

    resolved = resolve_block_signal_requirements(
        agent_configs,
        contract_variant="cfg-v2",
        provider=provider,
    )

    assert resolved.contract_variant == "cfg-v2"
    assert resolved.required_signals_by_device[0] == frozenset(
        {"import_price", "solar"}
    )


def test_resolver_supports_per_block_variant_overrides():
    provider = RegistryBlockSignalContractProvider(
        registry={
            "base": BlockSignalContractSet(
                variant="base",
                contracts={
                    "battery": BlockSignalContract(
                        block_type="battery",
                        required_signals=("import_price", "demand"),
                    ),
                    "heat_pump": BlockSignalContract(
                        block_type="heat_pump",
                        required_signals=("import_price", "demand", "outdoor_temp"),
                    ),
                },
            ),
            "battery-min": BlockSignalContractSet(
                variant="battery-min",
                contracts={
                    "battery": BlockSignalContract(
                        block_type="battery",
                        required_signals=("import_price",),
                    ),
                },
            ),
        }
    )
    agent_configs = [
        {
            "agent_name": "home_0",
            "devices": [
                {"type": "battery", "device_name": "bat_0"},
                {"type": "heat_pump", "device_name": "hp_0"},
            ],
        }
    ]
    resolved = resolve_block_signal_requirements(
        agent_configs,
        contract_variant="base",
        block_contract_variants={"battery": "battery-min"},
        provider=provider,
    )

    assert resolved.required_signals_by_device[0] == frozenset({"import_price"})
    assert resolved.required_signals_by_device[1] == frozenset(
        {"import_price", "demand", "outdoor_temp"}
    )
    assert resolved.contract_variant.startswith("composed[")
