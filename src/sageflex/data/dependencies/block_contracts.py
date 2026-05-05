"""Providers and helpers for variant-keyed block signal contracts."""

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

DEFAULT_CONTRACT_VARIANT = "hems-block-signals"

_CANONICAL_BLOCK_TYPE_SET = frozenset(CANONICAL_BLOCK_TYPES)
_CANONICAL_SIGNAL_SET = frozenset(CANONICAL_SIGNALS)


def _signal_tuple(*signals: SignalName) -> tuple[SignalName, ...]:
    """Deduplicate seed literals while preserving their first-seen order."""
    return tuple(dict.fromkeys(signals))


_CONTRACT_REGISTRY: dict[str, BlockSignalContractSet] = {
    DEFAULT_CONTRACT_VARIANT: BlockSignalContractSet(
        variant=DEFAULT_CONTRACT_VARIANT,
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
    deduped = tuple(dict.fromkeys(str(signal) for signal in raw))
    if not deduped:
        raise ValueError(f"{context} required_signals must not be empty.")
    unknown = sorted(
        signal for signal in deduped if signal not in _CANONICAL_SIGNAL_SET
    )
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
        raw_block_type = str(raw_contract.get("block_type", block_type))
        required_signals = raw_contract.get(
            "required_signals", raw_contract.get("signals")
        )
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
    return replace(
        contract, required_signals=tuple(dict.fromkeys(contract.required_signals))
    )


def _parse_contract_set_payload(
    raw_contract_set: Any,
    *,
    context: str,
) -> BlockSignalContractSet:
    if isinstance(raw_contract_set, BlockSignalContractSet):
        contract_set = raw_contract_set
    elif isinstance(raw_contract_set, dict):
        if "variant" not in raw_contract_set:
            raise ValueError(f"{context} must define a non-empty variant.")
        if "contracts" not in raw_contract_set:
            raise ValueError(f"{context} must define a contracts object.")
        raw_variant = raw_contract_set["variant"]
        variant = str(raw_variant).strip()
        contracts_raw = raw_contract_set["contracts"]
        if not variant:
            raise ValueError(f"{context} must define a non-empty variant.")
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
        contract_set = BlockSignalContractSet(variant=variant, contracts=contracts)
    else:
        raise TypeError(f"{context} must be a BlockSignalContractSet or dict.")

    resolved_variant = str(contract_set.variant).strip()
    if not resolved_variant:
        raise ValueError(f"{context} must define a non-empty variant.")
    return replace(contract_set, variant=resolved_variant)


class RegistryBlockSignalContractProvider(BlockSignalContractProvider):
    """Provider backed by an in-memory registry."""

    def __init__(
        self, registry: dict[str, BlockSignalContractSet] | None = None
    ) -> None:
        self._registry = dict(_CONTRACT_REGISTRY if registry is None else registry)

    def list_contract_set_variants(self) -> tuple[str, ...]:
        return tuple(sorted(self._registry))

    def get_contract_set_for_variant(self, variant: str) -> BlockSignalContractSet:
        if variant not in self._registry:
            raise ValueError(
                f"Unsupported block contract variant {variant!r}. "
                f"Supported variants: {self.list_contract_set_variants()}"
            )
        contract = _parse_contract_set_payload(
            self._registry[variant],
            context=f"Registry contract {variant!r}",
        )
        if contract.variant != variant:
            raise ValueError(
                f"Registry contract key {variant!r} does not match payload variant {contract.variant!r}."
            )
        return _defensive_copy(contract)


class JsonBlockSignalContractProvider(BlockSignalContractProvider):
    """Provider that loads contracts from JSON files on disk."""

    def __init__(
        self, contracts_dir: str | Path, *, glob_pattern: str = "*.json"
    ) -> None:
        self._contracts_dir = Path(contracts_dir)
        self._glob_pattern = glob_pattern

    def _variant_to_path_map(self) -> dict[str, Path]:
        if not self._contracts_dir.exists():
            raise ValueError(
                f"Contracts directory does not exist: {self._contracts_dir}"
            )
        variant_to_path: dict[str, Path] = {}
        for path in sorted(self._contracts_dir.glob(self._glob_pattern)):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError(f"Contract file {path} must contain a JSON object.")
            raw_variant = raw.get("variant", "")
            variant = str(raw_variant)
            if not variant:
                raise ValueError(
                    f"Contract file {path} is missing non-empty 'variant'."
                )
            if variant in variant_to_path:
                raise ValueError(
                    f"Duplicate contract variant {variant!r} in files "
                    f"{variant_to_path[variant]} and {path}."
                )
            variant_to_path[variant] = path
        return variant_to_path

    def list_contract_set_variants(self) -> tuple[str, ...]:
        return tuple(sorted(self._variant_to_path_map()))

    def get_contract_set_for_variant(self, variant: str) -> BlockSignalContractSet:
        variant_to_path = self._variant_to_path_map()
        if variant not in variant_to_path:
            raise ValueError(
                f"Unsupported block contract variant {variant!r}. "
                f"Supported variants: {tuple(sorted(variant_to_path))}"
            )
        path = variant_to_path[variant]
        raw = json.loads(path.read_text(encoding="utf-8"))
        contract = _parse_contract_set_payload(
            raw,
            context=f"JSON contract file {path}",
        )
        if contract.variant != variant:
            raise ValueError(
                f"JSON contract file {path} variant {contract.variant!r} does not match requested variant {variant!r}."
            )
        return _defensive_copy(contract)


class EnvClassBlockSignalContractProvider(BlockSignalContractProvider):
    """Provider that reads variant-keyed contract sets from an environment class."""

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
                f"{self._env_class.__name__} contract map must be a dict[variant, contract_set]."
            )

        contracts: dict[str, BlockSignalContractSet] = {}
        for raw_variant, raw_contract_set in raw_map.items():
            variant = str(raw_variant)
            if not variant:
                raise ValueError(
                    f"{self._env_class.__name__} defines an empty contract variant key."
                )
            contract_set = _parse_contract_set_payload(
                raw_contract_set,
                context=f"{self._env_class.__name__} contract {variant!r}",
            )
            if contract_set.variant != variant:
                raise ValueError(
                    f"{self._env_class.__name__} contract key {variant!r} does not match payload variant {contract_set.variant!r}."
                )
            contracts[variant] = contract_set
        return contracts

    def list_contract_set_variants(self) -> tuple[str, ...]:
        return tuple(sorted(self._load_contract_map()))

    def get_contract_set_for_variant(self, variant: str) -> BlockSignalContractSet:
        contracts = self._load_contract_map()
        if variant not in contracts:
            raise ValueError(
                f"Unsupported block contract variant {variant!r}. "
                f"Supported variants: {tuple(sorted(contracts))}"
            )
        return _defensive_copy(contracts[variant])


_DEFAULT_PROVIDER = RegistryBlockSignalContractProvider()


def list_contract_set_variants(
    provider: BlockSignalContractProvider | None = None,
) -> tuple[str, ...]:
    """Return supported variants from the given provider."""

    resolved_provider = _DEFAULT_PROVIDER if provider is None else provider
    return tuple(sorted(resolved_provider.list_contract_set_variants()))


def get_contract_set_for_variant(
    variant: str = DEFAULT_CONTRACT_VARIANT,
    *,
    provider: BlockSignalContractProvider | None = None,
) -> BlockSignalContractSet:
    """Resolve one contract set by variant from the given provider."""

    resolved_provider = _DEFAULT_PROVIDER if provider is None else provider
    return resolved_provider.get_contract_set_for_variant(variant)
