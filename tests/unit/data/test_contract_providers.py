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
    get_contract_set,
    list_contract_versions,
)


def _contract_set(version: str, required_signals: tuple[str, ...]) -> BlockSignalContractSet:
    return BlockSignalContractSet(
        version=version,
        contracts={
            "battery": BlockSignalContract(
                block_type="battery",
                required_signals=required_signals,
            )
        },
    )


def test_registry_provider_custom_registry_supports_sorted_versions():
    provider = RegistryBlockSignalContractProvider(
        registry={
            "v10": _contract_set("v10", ("import_price", "demand")),
            "v2": _contract_set("v2", ("import_price", "solar")),
        }
    )
    assert provider.list_versions() == ("v10", "v2")
    assert list_contract_versions(provider=provider) == ("v10", "v2")
    assert get_contract_set("v2", provider=provider).version == "v2"


def test_registry_provider_returns_defensive_copy():
    provider = RegistryBlockSignalContractProvider(
        registry={"v1": _contract_set("v1", ("import_price", "demand"))}
    )
    contract = provider.get_contract("v1")
    contract.contracts["battery"] = BlockSignalContract(
        block_type="battery", required_signals=("import_price",)
    )
    fresh = provider.get_contract("v1")
    assert fresh.contracts["battery"].required_signals == ("import_price", "demand")


def test_json_provider_lists_versions_and_gets_contract(tmp_path):
    (tmp_path / "b.json").write_text(
        json.dumps(
            {
                "version": "v2",
                "contracts": {"battery": ["import_price", "solar"]},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "a.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "contracts": {"battery": ["import_price", "demand"]},
            }
        ),
        encoding="utf-8",
    )

    provider = JsonBlockSignalContractProvider(tmp_path)
    assert provider.list_versions() == ("v1", "v2")
    assert provider.get_contract("v1").contracts["battery"].required_signals == (
        "import_price",
        "demand",
    )


def test_json_provider_unknown_version_lists_supported_versions(tmp_path):
    (tmp_path / "v1.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "contracts": {"battery": ["import_price", "demand"]},
            }
        ),
        encoding="utf-8",
    )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="Supported versions"):
        provider.get_contract("v999")


def test_json_provider_duplicate_versions_raise(tmp_path):
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(
            json.dumps(
                {
                    "version": "v1",
                    "contracts": {"battery": ["import_price", "demand"]},
                }
            ),
            encoding="utf-8",
        )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="Duplicate contract version"):
        provider.list_versions()


def test_json_provider_rejects_unknown_signal(tmp_path):
    (tmp_path / "v1.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "contracts": {"battery": ["import_price", "mystery_signal"]},
            }
        ),
        encoding="utf-8",
    )
    provider = JsonBlockSignalContractProvider(tmp_path)
    with pytest.raises(ValueError, match="unknown signals"):
        provider.get_contract("v1")


def test_env_class_provider_reads_block_signal_contracts_attribute():
    class DummyEnv:
        BLOCK_SIGNAL_CONTRACTS = {
            "v1": {"contracts": {"battery": ["import_price", "demand"]}},
        }

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    assert provider.list_versions() == ("v1",)
    assert provider.get_contract("v1").contracts["battery"].required_signals == (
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
    assert provider.list_versions() == ("v2",)
    assert provider.get_contract("v2").version == "v2"


def test_env_class_provider_missing_contract_map_raises():
    class DummyEnv:
        pass

    provider = EnvClassBlockSignalContractProvider(DummyEnv)
    with pytest.raises(ValueError, match="must define BLOCK_SIGNAL_CONTRACTS"):
        provider.list_versions()
