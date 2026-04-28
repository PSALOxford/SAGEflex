"""Providers and helpers for versioned block signal contracts."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from .types import (
    CANONICAL_BLOCK_TYPES,
    CANONICAL_SIGNALS,
    BlockSignalContract,
    BlockSignalContractProvider,
    BlockSignalContractSet,
    SignalName,
)

DEFAULT_CONTRACT_VERSION = "hems-block-signals-v1"

_CANONICAL_BLOCK_TYPE_SET = frozenset(CANONICAL_BLOCK_TYPES)
_CANONICAL_SIGNAL_SET = frozenset(CANONICAL_SIGNALS)


def _signal_tuple(*signals: SignalName) -> tuple[SignalName, ...]:
    """Deduplicate seed literals while preserving their first-seen order."""
    return tuple(dict.fromkeys(signals))


_CONTRACT_REGISTRY: dict[str, BlockSignalContractSet] = {
    DEFAULT_CONTRACT_VERSION: BlockSignalContractSet(
        version=DEFAULT_CONTRACT_VERSION,
        contracts={
            "battery": BlockSignalContract(
                block_type="battery",
                required_signals=_signal_tuple(
                    "import_price",
                    "export_price",
                    "demand",
                    "solar",
                ),
            ),
            "heat_pump": BlockSignalContract(
                block_type="heat_pump",
                required_signals=_signal_tuple(
                    "import_price",
                    "export_price",
                    "demand",
                    "solar",
                    "outdoor_temp",
                ),
            ),
            "gen": BlockSignalContract(
                block_type="gen",
                required_signals=_signal_tuple(
                    "import_price",
                    "export_price",
                    "demand",
                    "solar",
                ),
            ),
        },
    )
}


def _defensive_copy(contract: BlockSignalContractSet) -> BlockSignalContractSet:
    return replace(
        contract,
        contracts={k: replace(v) for k, v in contract.contracts.items()},
    )


def _normalize_required_signals(raw: Any, *, context: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{context} required_signals must be a list or tuple.")
    deduped = tuple(dict.fromkeys(str(signal).strip() for signal in raw))
    if not deduped:
        raise ValueError(f"{context} required_signals must not be empty.")
    unknown = sorted(signal for signal in deduped if signal not in _CANONICAL_SIGNAL_SET)
    if unknown:
        raise ValueError(f"{context} defines unknown signals: {unknown}")
    return deduped


def _coerce_contract_entry(
    block_type: str,
    raw_contract: Any,
    *,
    context: str,
) -> BlockSignalContract:
    if block_type not in _CANONICAL_BLOCK_TYPE_SET:
        raise ValueError(
            f"{context} defines unknown block type {block_type!r}. "
            f"Supported types: {CANONICAL_BLOCK_TYPES}."
        )

    if isinstance(raw_contract, BlockSignalContract):
        contract = raw_contract
    elif isinstance(raw_contract, dict):
        raw_block_type = str(raw_contract.get("block_type", block_type)).strip()
        required_signals = raw_contract.get("required_signals", raw_contract.get("signals"))
        if required_signals is None:
            raise ValueError(
                f"{context} block {block_type!r} must define required_signals."
            )
        contract = BlockSignalContract(
            block_type=raw_block_type,
            required_signals=_normalize_required_signals(
                required_signals,
                context=f"{context} block {block_type!r}",
            ),
        )
    elif isinstance(raw_contract, (list, tuple)):
        contract = BlockSignalContract(
            block_type=block_type,
            required_signals=_normalize_required_signals(
                raw_contract,
                context=f"{context} block {block_type!r}",
            ),
        )
    else:
        raise TypeError(
            f"{context} block {block_type!r} must be a BlockSignalContract, dict, or list of signals."
        )

    if contract.block_type != block_type:
        raise ValueError(
            f"{context} block {block_type!r} has mismatched block_type {contract.block_type!r}."
        )
    return replace(contract, required_signals=tuple(dict.fromkeys(contract.required_signals)))


def _coerce_contract_set(
    version: str,
    raw_contract_set: Any,
    *,
    context: str,
) -> BlockSignalContractSet:
    if isinstance(raw_contract_set, BlockSignalContractSet):
        contract_set = raw_contract_set
    elif isinstance(raw_contract_set, dict):
        if "contracts" in raw_contract_set:
            contracts_raw = raw_contract_set["contracts"]
            version = str(raw_contract_set.get("version", version)).strip()
        else:
            contracts_raw = raw_contract_set
        if not version:
            raise ValueError(f"{context} must define a non-empty version.")
        if not isinstance(contracts_raw, dict):
            raise TypeError(f"{context} contracts must be a dict.")
        contracts: dict[str, BlockSignalContract] = {}
        for raw_block_type, raw_contract in contracts_raw.items():
            block_type = str(raw_block_type).strip()
            contracts[block_type] = _coerce_contract_entry(
                block_type,
                raw_contract,
                context=context,
            )
        contract_set = BlockSignalContractSet(version=version, contracts=contracts)
    else:
        raise TypeError(f"{context} must be a BlockSignalContractSet or dict.")

    resolved_version = str(contract_set.version).strip()
    if not resolved_version:
        raise ValueError(f"{context} must define a non-empty version.")
    return replace(contract_set, version=resolved_version)


class RegistryBlockSignalContractProvider(BlockSignalContractProvider):
    """Provider backed by an in-memory registry."""

    def __init__(
        self, registry: dict[str, BlockSignalContractSet] | None = None
    ) -> None:
        self._registry = dict(_CONTRACT_REGISTRY if registry is None else registry)

    def list_versions(self) -> tuple[str, ...]:
        return tuple(sorted(self._registry))

    def get_contract(self, version: str) -> BlockSignalContractSet:
        if version not in self._registry:
            raise ValueError(
                f"Unsupported block contract version {version!r}. "
                f"Supported versions: {self.list_versions()}"
            )
        contract = _coerce_contract_set(
            version,
            self._registry[version],
            context=f"Registry contract {version!r}",
        )
        return _defensive_copy(contract)


class JsonBlockSignalContractProvider(BlockSignalContractProvider):
    """Provider that loads contracts from JSON files on disk."""

    def __init__(self, contracts_dir: str | Path, *, glob_pattern: str = "*.json") -> None:
        self._contracts_dir = Path(contracts_dir)
        self._glob_pattern = glob_pattern

    def _version_to_path_map(self) -> dict[str, Path]:
        if not self._contracts_dir.exists():
            raise ValueError(
                f"Contracts directory does not exist: {self._contracts_dir}"
            )
        version_to_path: dict[str, Path] = {}
        for path in sorted(self._contracts_dir.glob(self._glob_pattern)):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError(f"Contract file {path} must contain a JSON object.")
            version = str(raw.get("version", "")).strip()
            if not version:
                raise ValueError(f"Contract file {path} is missing non-empty 'version'.")
            if version in version_to_path:
                raise ValueError(
                    f"Duplicate contract version {version!r} in files "
                    f"{version_to_path[version]} and {path}."
                )
            version_to_path[version] = path
        return version_to_path

    def list_versions(self) -> tuple[str, ...]:
        return tuple(sorted(self._version_to_path_map()))

    def get_contract(self, version: str) -> BlockSignalContractSet:
        version_to_path = self._version_to_path_map()
        if version not in version_to_path:
            raise ValueError(
                f"Unsupported block contract version {version!r}. "
                f"Supported versions: {tuple(sorted(version_to_path))}"
            )
        path = version_to_path[version]
        raw = json.loads(path.read_text(encoding="utf-8"))
        contract = _coerce_contract_set(
            version,
            raw,
            context=f"JSON contract file {path}",
        )
        return _defensive_copy(contract)


class EnvClassBlockSignalContractProvider(BlockSignalContractProvider):
    """Provider that reads versioned contract sets from an environment class."""

    def __init__(self, env_class: type[Any]) -> None:
        self._env_class = env_class

    def _load_contract_map(self) -> dict[str, BlockSignalContractSet]:
        if hasattr(self._env_class, "get_block_signal_contracts"):
            raw_map = self._env_class.get_block_signal_contracts()
        elif hasattr(self._env_class, "BLOCK_SIGNAL_CONTRACTS"):
            raw_map = self._env_class.BLOCK_SIGNAL_CONTRACTS
        else:
            raise ValueError(
                f"{self._env_class.__name__} must define BLOCK_SIGNAL_CONTRACTS "
                "or get_block_signal_contracts()."
            )

        if not isinstance(raw_map, dict):
            raise TypeError(
                f"{self._env_class.__name__} contract map must be a dict[version, contract_set]."
            )

        contracts: dict[str, BlockSignalContractSet] = {}
        for raw_version, raw_contract_set in raw_map.items():
            version = str(raw_version).strip()
            if not version:
                raise ValueError(
                    f"{self._env_class.__name__} defines an empty contract version key."
                )
            contracts[version] = _coerce_contract_set(
                version,
                raw_contract_set,
                context=f"{self._env_class.__name__} contract {version!r}",
            )
        return contracts

    def list_versions(self) -> tuple[str, ...]:
        return tuple(sorted(self._load_contract_map()))

    def get_contract(self, version: str) -> BlockSignalContractSet:
        contracts = self._load_contract_map()
        if version not in contracts:
            raise ValueError(
                f"Unsupported block contract version {version!r}. "
                f"Supported versions: {tuple(sorted(contracts))}"
            )
        return _defensive_copy(contracts[version])


_DEFAULT_PROVIDER = RegistryBlockSignalContractProvider()


def list_contract_versions(
    provider: BlockSignalContractProvider | None = None,
) -> tuple[str, ...]:
    """Return supported versions from the given provider."""

    resolved_provider = _DEFAULT_PROVIDER if provider is None else provider
    return tuple(sorted(resolved_provider.list_versions()))


def get_contract_set(
    version: str = DEFAULT_CONTRACT_VERSION,
    *,
    provider: BlockSignalContractProvider | None = None,
) -> BlockSignalContractSet:
    """Resolve one contract set by version from the given provider."""

    resolved_provider = _DEFAULT_PROVIDER if provider is None else provider
    return resolved_provider.get_contract(version)
