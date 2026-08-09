"""Explicit built-in algorithm mapping with exact-name lookup."""

from types import MappingProxyType

from .api import AlgorithmEntry
from .differentiable_hems import DIFFERENTIABLE_HEMS_ENTRY
from .ippo import IPPO_ENTRY, PRDL_IPPO_ENTRY
from .mappo import MAPPO_ENTRY, PRDL_MAPPO_ENTRY
from .qmix import PRDL_QMIX_ENTRY, QMIX_ENTRY


ALGORITHMS = MappingProxyType(
    {
        IPPO_ENTRY.name: IPPO_ENTRY,
        MAPPO_ENTRY.name: MAPPO_ENTRY,
        PRDL_IPPO_ENTRY.name: PRDL_IPPO_ENTRY,
        PRDL_MAPPO_ENTRY.name: PRDL_MAPPO_ENTRY,
        QMIX_ENTRY.name: QMIX_ENTRY,
        PRDL_QMIX_ENTRY.name: PRDL_QMIX_ENTRY,
        DIFFERENTIABLE_HEMS_ENTRY.name: DIFFERENTIABLE_HEMS_ENTRY,
    }
)


def get_algorithm(name: str) -> AlgorithmEntry:
    """Return one exact built-in entry or name every available algorithm."""
    if not isinstance(name, str) or name not in ALGORITHMS:
        available = ", ".join(ALGORITHMS)
        raise ValueError(
            f"Unknown algorithm={name!r}. Available algorithms: {available}."
        )
    return ALGORITHMS[name]
