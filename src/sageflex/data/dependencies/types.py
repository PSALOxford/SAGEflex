"""Core data dependency types for block-aware signal requirements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

SignalName: TypeAlias = str
BlockType: TypeAlias = str

CANONICAL_SIGNALS: Final[tuple[SignalName, ...]] = (
    "import_price",
    "export_price",
    "demand",
    "solar",
    "outdoor_temp",
)

CANONICAL_BLOCK_TYPES: Final[tuple[BlockType, ...]] = ("battery", "heat_pump", "gen")


@dataclass(frozen=True)
class BlockSignalContract:
    """Signal requirements for one block type."""

    block_type: BlockType
    required_signals: tuple[SignalName, ...]


@dataclass(frozen=True)
class BlockSignalContractSet:
    """Variant set of block signal contracts."""

    variant: str
    contracts: dict[BlockType, BlockSignalContract]


class BlockSignalContractProvider(Protocol):
    """Interface for retrieving variant-keyed block signal contracts."""

    def get_contract_set_for_variant(self, variant: str) -> BlockSignalContractSet:
        """Return a defensive copy of a contract set for ``variant``."""
        ...

    def list_contract_set_variants(self) -> tuple[str, ...]:
        """Return supported variants in deterministic order."""
        ...


@dataclass(frozen=True)
class DeviceRef:
    """Flattened concrete device identity used by dependency resolution."""

    flat_index: int
    agent_name: str
    device_name: str
    block_type: BlockType


@dataclass(frozen=True)
class ResolvedSignalRequirements:
    """Resolved signal requirements over concrete devices for one env config."""

    contract_variant: str
    devices: tuple[DeviceRef, ...]
    required_signals_by_device: dict[int, frozenset[SignalName]]
    required_devices_by_signal: dict[SignalName, frozenset[int]]
