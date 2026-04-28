"""Registry of versioned block signal contracts."""

from __future__ import annotations

from dataclasses import replace

from .types import (
    BlockSignalContract,
    BlockSignalContractProvider,
    BlockSignalContractSet,
    SignalName,
)

DEFAULT_CONTRACT_VERSION = "hems-block-signals-v1"


def _signal_tuple(*signals: SignalName) -> tuple[SignalName, ...]:
    return tuple(dict.fromkeys(signals))


# LIST CONTRACTS HERE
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


class RegistryBlockSignalContractProvider(BlockSignalContractProvider):
    """Protocol implementation backed by the in-code contract registry."""

    def get_contract(self, version: str) -> BlockSignalContractSet:
        """Return a defensive copy of a contract set for ``version``.

        Args:
            version: The version string of the contract set to retrieve.

        Returns:
            A defensive copy of the BlockSignalContractSet for the specified version.
        """
        if version not in _CONTRACT_REGISTRY:
            raise ValueError(
                f"Unsupported block contract version {version!r}. "
                f"Supported versions: {self.list_versions()}"
            )
        contract = _CONTRACT_REGISTRY[version]
        # Return a defensive copy by recursively replacing dataclass instances
        return replace(
            contract,
            contracts={k: replace(v) for k, v in contract.contracts.items()},
        )

    def list_versions(self) -> tuple[str, ...]:
        """Return supported contract versions in deterministic order.
        Returns:
            A tuple of supported contract version strings.
        """
        # Sort version strings for deterministic order
        return tuple(sorted(_CONTRACT_REGISTRY))


_DEFAULT_PROVIDER = RegistryBlockSignalContractProvider()


def list_contract_versions() -> tuple[str, ...]:
    """Return supported contract versions."""

    return _DEFAULT_PROVIDER.list_versions()


def get_contract_set(version: str = DEFAULT_CONTRACT_VERSION) -> BlockSignalContractSet:
    """Return a defensive copy of a registered contract set."""

    return _DEFAULT_PROVIDER.get_contract(version)
