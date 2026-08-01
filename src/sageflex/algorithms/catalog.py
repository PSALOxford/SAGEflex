"""Explicit built-in algorithm mapping with exact-name lookup."""

from types import MappingProxyType

from .api import AlgorithmEntry
from .differentiable_hems import DIFFERENTIABLE_HEMS_ENTRY
from .ippo import IPPO_ENTRY
from .primal_dual_marl import PRIMAL_DUAL_ENTRY


ALGORITHMS = MappingProxyType(
    {
        IPPO_ENTRY.name: IPPO_ENTRY,
        PRIMAL_DUAL_ENTRY.name: PRIMAL_DUAL_ENTRY,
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
