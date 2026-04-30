"""Resolve per-device signal requirements from grouped agent configs."""

from __future__ import annotations

import warnings
from typing import Any

from .block_contracts import DEFAULT_CONTRACT_VARIANT, get_contract_set_for_variant
from .types import (
    CANONICAL_BLOCK_TYPES,
    CANONICAL_SIGNALS,
    BlockType,
    BlockSignalContractProvider,
    BlockSignalContractSet,
    DeviceRef,
    ResolvedSignalRequirements,
    SignalName,
)

# frozenset is to set what tuple is to list - an immutable version that supports fast membership testing.
# We use it here to efficiently check if block types and signals in contracts are part of the canonical sets.
_CANONICAL_BLOCK_TYPE_SET = frozenset(CANONICAL_BLOCK_TYPES)
_CANONICAL_SIGNAL_SET = frozenset(CANONICAL_SIGNALS)


def _resolve_agent_name(agent_cfg: dict[str, Any], agent_idx: int) -> str:
    fallback = f"agent_{agent_idx}"
    if "agent_name" not in agent_cfg:
        warnings.warn(
            f"agent_configs[{agent_idx}] missing agent_name; using default {fallback!r}.",
            stacklevel=3,
        )
        return fallback
    raw_name = str(agent_cfg["agent_name"]).strip()
    if not raw_name:
        warnings.warn(
            f"agent_configs[{agent_idx}] has empty agent_name; using default {fallback!r}.",
            stacklevel=3,
        )
        return fallback
    return raw_name


def _resolve_device_name(
    device_cfg: dict[str, Any],
    *,
    agent_idx: int,
    local_idx: int,
    fallback: str,
) -> str:
    if "device_name" not in device_cfg:
        warnings.warn(
            f"agent_configs[{agent_idx}]['devices'][{local_idx}] missing device_name; using default {fallback!r}.",
            stacklevel=3,
        )
        return fallback
    raw_name = str(device_cfg["device_name"]).strip()
    if not raw_name:
        warnings.warn(
            f"agent_configs[{agent_idx}]['devices'][{local_idx}] has empty device_name; using default {fallback!r}.",
            stacklevel=3,
        )
        return fallback
    return raw_name


def _parse_block_type(raw_type: Any) -> BlockType:
    block_type = str(raw_type).strip()
    if block_type not in _CANONICAL_BLOCK_TYPE_SET:
        raise ValueError(
            f"Unsupported device type {raw_type!r}. "
            f"Supported types: {CANONICAL_BLOCK_TYPES}."
        )
    return block_type


def _validate_contract_shape(contract_set: BlockSignalContractSet) -> None:
    # Collect unknown block types across all contracts
    unknown_block_types = sorted(
        block_type
        for block_type in contract_set.contracts
        if block_type not in _CANONICAL_BLOCK_TYPE_SET
    )
    # if non-empty, raise error
    if unknown_block_types:
        raise ValueError(
            f"Contract variant {contract_set.variant!r} defines unknown block types: {unknown_block_types}"
        )

    # iterate over contracts
    for key, contract in contract_set.contracts.items():
        # Check that contract.block_type matches the key
        if contract.block_type != key:
            raise ValueError(
                f"Contract variant {contract_set.variant!r} has mismatched block_type for key {key!r}: "
                f"{contract.block_type!r}"
            )

        # Collect unknown signals
        unknown_signals = sorted(
            signal
            for signal in contract.required_signals
            if signal not in _CANONICAL_SIGNAL_SET
        )
        # if non-empty, raise error with contract version and block type context
        if unknown_signals:
            raise ValueError(
                f"Contract variant {contract_set.variant!r} block {key!r} defines unknown signals: {unknown_signals}"
            )


def _extract_used_block_types(agent_configs: list[dict[str, Any]]) -> set[BlockType]:
    used: set[BlockType] = set()

    # iterate over agents
    for agent_idx, agent_cfg in enumerate(agent_configs):
        if not isinstance(agent_cfg, dict):
            raise TypeError(f"agent_configs[{agent_idx}] must be a dict.")
        if "devices" not in agent_cfg:
            raise ValueError(
                f"agent_configs[{agent_idx}] must define a 'devices' list."
            )
        raw_devices = agent_cfg["devices"]
        if not isinstance(raw_devices, list) or len(raw_devices) == 0:
            raise ValueError(
                f"agent_configs[{agent_idx}]['devices'] must be a non-empty list."
            )

        # iterate over devices for this agent
        for local_idx, device_cfg in enumerate(raw_devices):
            if not isinstance(device_cfg, dict):
                raise TypeError(
                    f"agent_configs[{agent_idx}]['devices'][{local_idx}] must be a dict."
                )
            # Extract and validate block type, adding to used set
            used.add(_parse_block_type(device_cfg.get("type")))
    return used


def _compose_contract_set_for_block_variants(
    agent_configs: list[dict[str, Any]],
    *,
    default_contract_variant: str,
    block_contract_variants: dict[str, str] | None,
    provider: BlockSignalContractProvider | None,
) -> BlockSignalContractSet:
    # sort alphanumerically by block type
    used_block_types = sorted(_extract_used_block_types(agent_configs))
    base_variant = str(default_contract_variant).strip()
    if not base_variant:
        raise ValueError("Default contract variant must be non-empty.")

    # load contract set for the default variant
    base_contract_set = get_contract_set_for_variant(base_variant, provider=provider)
    composed_contracts = dict(base_contract_set.contracts)

    # apply any per-block overrides
    overrides: dict[str, str] = {}
    if block_contract_variants is not None:
        if not isinstance(block_contract_variants, dict):
            raise TypeError("block_contract_variants must be a dict[str, str].")

        # Validate that all keys in block_contract_variants are valid block types
        for raw_block_type, raw_variant in block_contract_variants.items():
            # validate
            block_type = _parse_block_type(raw_block_type)
            variant = str(raw_variant).strip()
            if not variant:
                raise ValueError(
                    f"block_contract_variants[{block_type!r}] must be non-empty."
                )
            overrides[block_type] = variant

    selected_by_block: dict[str, str] = {}
    # Iterate over used block types and determine which variant to use for each, applying overrides as needed
    for block_type in used_block_types:
        selected_variant = overrides.get(block_type, base_variant)
        selected_by_block[block_type] = selected_variant
        selected_set = get_contract_set_for_variant(selected_variant, provider=provider)
        contract = selected_set.contracts.get(block_type)
        if contract is None:
            raise ValueError(
                f"Contract variant {selected_variant!r} does not define block type {block_type!r}."
            )
        composed_contracts[block_type] = contract

    # Create a composed variant name that reflects the overrides
    if any(v != base_variant for v in selected_by_block.values()):
        parts = ", ".join(
            f"{block}={selected_by_block[block]}" for block in sorted(selected_by_block)
        )
        composed_variant = f"composed[{parts}]"
    else:
        composed_variant = base_variant

    return BlockSignalContractSet(
        variant=composed_variant, contracts=composed_contracts
    )


def resolve_block_signal_requirements(
    agent_configs: list[dict[str, Any]],
    *,  # makes contract selectors keyword-only to avoid accidental misplacement
    contract_variant: str = DEFAULT_CONTRACT_VARIANT,
    block_contract_variants: dict[str, str] | None = None,
    provider: BlockSignalContractProvider | None = None,
) -> ResolvedSignalRequirements:
    """Resolve required signals for each device in ``agent_configs``.

    Args:
        agent_configs: List of agent configuration dicts, each containing an "agent_name" and a "devices" list. Each device dict must contain a "type" (block type) and may optionally contain a "device_name".
        contract_variant: Default variant of the block signal contract set.
        block_contract_variants: Optional per-block override map, e.g.
            {"battery": "battery-v2", "heat_pump": "hp-v3"}.
    Returns:
        A ResolvedSignalRequirements instance containing resolved per-device requirements.
    """
    contract_set = _compose_contract_set_for_block_variants(
        agent_configs,
        default_contract_variant=contract_variant,
        block_contract_variants=block_contract_variants,
        provider=provider,
    )
    return resolve_block_signal_requirements_for_contract(agent_configs, contract_set)


def resolve_block_signal_requirements_for_contract(
    agent_configs: list[dict[str, Any]],
    contract_set: BlockSignalContractSet,
) -> ResolvedSignalRequirements:
    """Resolve requirements using an explicit ``BlockSignalContractSet``.

    Args:
        agent_configs: List of agent configuration dicts, each containing an "agent_name" and a "devices" list. Each device dict must contain a "type" (block type) and may optionally contain a "device_name".
        contract_set: The BlockSignalContractSet to use for resolution. Must be well-formed with block types and signals defined in the canonical sets.
    Returns:
        A ResolvedSignalRequirements instance containing the resolved signal requirements for each device based on the specified contract set.
    """

    _validate_contract_shape(contract_set)

    devices: list[DeviceRef] = []
    required_signals_by_device: dict[int, frozenset[SignalName]] = {}
    required_devices_by_signal: dict[SignalName, set[int]] = {
        signal: set() for signal in CANONICAL_SIGNALS
    }

    # iterate over agents defined in config.
    # This implementation assumes there is no formal definition (e.g. classes or type hints)
    # for the structure of agent_configs.
    for agent_idx, agent_cfg in enumerate(agent_configs):
        # TODO: Are these checks performed somewhere else?? If so, this is redundant
        # Check that agent_cfg is a dict
        if not isinstance(agent_cfg, dict):
            raise TypeError(f"agent_configs[{agent_idx}] must be a dict.")

        # Extract agent name and default with warning when missing/empty.
        agent_name = _resolve_agent_name(agent_cfg, agent_idx)

        # Check that "devices" exists and is a non-empty list
        if "devices" not in agent_cfg:
            raise ValueError(
                f"agent_configs[{agent_idx}] must define a 'devices' list."
            )
        raw_devices = agent_cfg["devices"]
        if not isinstance(raw_devices, list) or len(raw_devices) == 0:
            raise ValueError(
                f"agent_configs[{agent_idx}]['devices'] must be a non-empty list."
            )

        # Track counts of each block type for default device naming
        per_type_counts: dict[BlockType, int] = {
            "battery": 0,
            "heat_pump": 0,
            "gen": 0,
        }
        # Iterate over devices for this agent
        for local_idx, device_cfg in enumerate(raw_devices):
            if not isinstance(device_cfg, dict):
                raise TypeError(
                    f"agent_configs[{agent_idx}]['devices'][{local_idx}] must be a dict."
                )

            # Extract and validate block type
            block_type = _parse_block_type(device_cfg.get("type"))
            default_name = f"{block_type}_{per_type_counts[block_type]}"  # e.g. "battery_0", "heat_pump_1", etc.
            per_type_counts[block_type] += 1
            device_name = _resolve_device_name(
                device_cfg,
                agent_idx=agent_idx,
                local_idx=local_idx,
                fallback=default_name,
            )

            # Add device ref to list of all devices with a flat index
            flat_index = len(devices)
            device_ref = DeviceRef(
                flat_index=flat_index,
                agent_name=agent_name,
                device_name=device_name,
                block_type=block_type,
            )
            devices.append(device_ref)

            # Look up contract for this block type in the contract set
            contract = contract_set.contracts.get(block_type)
            if contract is None:
                raise ValueError(
                    f"Contract variant {contract_set.variant!r} does not define signal requirements "
                    f"for block type {block_type!r}."
                )

            # Add required signals for this device to the mappings
            required_signals = frozenset(contract.required_signals)
            required_signals_by_device[flat_index] = required_signals
            for signal in required_signals:
                required_devices_by_signal[signal].add(flat_index)

    return ResolvedSignalRequirements(
        contract_variant=contract_set.variant,
        devices=tuple(devices),
        required_signals_by_device=required_signals_by_device,
        required_devices_by_signal={
            signal: frozenset(device_ids)
            for signal, device_ids in required_devices_by_signal.items()
        },
    )
