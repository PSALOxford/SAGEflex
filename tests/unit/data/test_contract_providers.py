"""Unit tests for block signal contract providers."""

from __future__ import annotations

import json

import pytest

from sageflex.data.dependencies import (
    BlockSignalContract,
    BlockSignalContractSet,
    EnvClassBlockSignalContractProvider,
    JsonBlockSignalContractProvider,
    RegistryBlockSignalContractProvider,
    get_contract_set_for_variant,
    list_contract_set_variants,
)


def _contract_set(variant: str, required_signals: tuple[str, ...]) -> BlockSignalContractSet:
    return BlockSignalContractSet(
        variant=variant,
        contracts={
            "battery": BlockSignalContract(
                block_type="battery",
                required_signals=required_signals,
            )
        },
    )


def test_registry_provider_custom_registry_supports_sorted_variants():
    provider = RegistryBlockSignalContractProvider(
        registry={
            "v10": _contract_set("v10", ("import_price", "demand")),
            "v2": _contract_set("v2", ("import_price", "solar")),
        }
    )
    assert provider.list_contract_set_variants() == ("v10", "v2")
    assert list_contract_set_variants(provider=provider) == ("v10", "v2")
    assert get_contract_set_for_variant("v2", provider=provider).variant == "v2"


def test_registry_provider_returns_defensive_copy():
    provider = RegistryBlockSignalContractProvider(
        registry={"v1": _contract_set("v1", ("import_price", "demand"))}
    )
    contract = provider.get_contract_set_for_variant("v1")
    contract.contracts["battery"] = BlockSignalContract(
        block_type="battery", required_signals=("import_price",)
    )
    fresh = provider.get_contract_set_for_variant("v1")
    assert fresh.contracts["battery"].required_signals == ("import_price", "demand")


def test_json_provider_lists_variants_and_gets_contract(tmp_path):
    (tmp_path / "b.json").write_text(
        json.dumps(
            {
                "variant": "v2",
                "contracts": {"battery": ["import_price", "solar"]},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "a.json").write_text(
        json.dumps(
            {
                "variant": "v1",
                "contracts": {"battery": ["import_price", "demand"]},
            }
        ),
        encoding="utf-8",
    )

    provider = JsonBlockSignalContractProvider(tmp_path)
    assert provider.list_contract_set_variants() == ("v1", "v2")
    assert provider.get_contract_set_for_variant("v1").contracts["battery"].required_signals == (
        "import_price",
        "demand",
    )


def test_json_provider_unknown_variant_lists_supported_variants(tmp_path):
    (tmp_path / "v1.json").write_text(
        json.dumps(
            {
                "variant": "v1",
                "contracts": {"battery": ["import_price", "demand"]},
            }
        ),
        encoding="utf-8",
    )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="Supported variants"):
        provider.get_contract_set_for_variant("v999")


def test_json_provider_duplicate_variants_raise(tmp_path):
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(
            json.dumps(
                {
                    "variant": "v1",
                    "contracts": {"battery": ["import_price", "demand"]},
                }
            ),
            encoding="utf-8",
    )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="Duplicate contract variant"):
        provider.list_contract_set_variants()


def test_json_provider_rejects_unknown_signal(tmp_path):
    (tmp_path / "v1.json").write_text(
        json.dumps(
            {
                "variant": "v1",
                "contracts": {"battery": ["import_price", "mystery_signal"]},
            }
        ),
        encoding="utf-8",
    )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="unknown signals"):
        provider.get_contract_set_for_variant("v1")


def test_env_class_provider_reads_block_signal_contracts_attribute():
    class DummyEnv:
        BLOCK_SIGNAL_CONTRACTS = {
            "v1": {
                "variant": "v1",
                "contracts": {"battery": ["import_price", "demand"]},
            },
        }

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    assert provider.list_contract_set_variants() == ("v1",)
    assert provider.get_contract_set_for_variant("v1").contracts["battery"].required_signals == (
        "import_price",
        "demand",
    )


def test_env_class_provider_uses_getter_if_present():
    class DummyEnv:
        @staticmethod
        def get_block_signal_contracts():
            return {
                "v2": _contract_set("v2", ("import_price", "solar")),
            }

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    assert provider.list_contract_set_variants() == ("v2",)
    assert provider.get_contract_set_for_variant("v2").variant == "v2"


def test_env_class_provider_missing_contract_map_raises():
    class DummyEnv:
        pass

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    with pytest.raises(ValueError, match="must define BLOCK_SIGNAL_CONTRACTS"):
        provider.list_contract_set_variants()


def test_json_provider_requires_variant_key(tmp_path):
    (tmp_path / "v1.json").write_text(
        json.dumps(
            {
                "contracts": {"battery": ["import_price", "demand"]},
            }
        ),
        encoding="utf-8",
    )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="missing non-empty 'variant'"):
        provider.list_contract_set_variants()


def test_env_class_provider_requires_strict_contract_payload_shape():
    class DummyEnv:
        BLOCK_SIGNAL_CONTRACTS = {
            "v1": {"battery": ["import_price", "demand"]},
        }

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    with pytest.raises(ValueError, match="must define a non-empty variant"):
        provider.list_contract_set_variants()


def test_env_class_provider_rejects_variant_key_payload_mismatch():
    class DummyEnv:
        BLOCK_SIGNAL_CONTRACTS = {
            "v1": {
                "variant": "v2",
                "contracts": {"battery": ["import_price", "demand"]},
            },
        }

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    with pytest.raises(ValueError, match="does not match payload variant"):
        provider.list_contract_set_variants()
