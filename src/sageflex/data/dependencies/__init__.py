"""Block-aware signal dependency framework."""

from .block_contracts import (
    DEFAULT_CONTRACT_VARIANT,
    EnvClassBlockSignalContractProvider,
    JsonBlockSignalContractProvider,
    RegistryBlockSignalContractProvider,
    get_contract_set_for_variant,
    list_contract_set_variants,
)
from .resolver import (
    resolve_block_signal_requirements,
    resolve_block_signal_requirements_for_contract,
)
from .types import (
    CANONICAL_BLOCK_TYPES,
    CANONICAL_SIGNALS,
    BlockSignalContract,
    BlockSignalContractProvider,
    BlockType,
    BlockSignalContractSet,
    DeviceRef,
    ResolvedSignalRequirements,
    SignalName,
)

__all__ = [
    "DEFAULT_CONTRACT_VARIANT",
    "EnvClassBlockSignalContractProvider",
    "JsonBlockSignalContractProvider",
    "RegistryBlockSignalContractProvider",
    "get_contract_set_for_variant",
    "list_contract_set_variants",
    "resolve_block_signal_requirements",
    "resolve_block_signal_requirements_for_contract",
    "CANONICAL_BLOCK_TYPES",
    "CANONICAL_SIGNALS",
    "SignalName",
    "BlockType",
    "BlockSignalContract",
    "BlockSignalContractProvider",
    "BlockSignalContractSet",
    "DeviceRef",
    "ResolvedSignalRequirements",
]
