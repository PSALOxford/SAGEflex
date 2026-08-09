"""Explicit built-in algorithm mapping with exact-name lookup."""

import re
from types import MappingProxyType
from typing import Any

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

_PROJECT_ALGORITHM_NAME = re.compile(r"[a-z][a-z0-9_-]*")


def get_algorithm(name: str) -> AlgorithmEntry:
    """Return one exact built-in entry or name every available algorithm."""
    if not isinstance(name, str) or name not in ALGORITHMS:
        available = ", ".join(ALGORITHMS)
        raise ValueError(
            f"Unknown algorithm={name!r}. Available algorithms: {available}."
        )
    return ALGORITHMS[name]


def resolve_algorithm_entry(
    name: Any,
    algorithm_entry: Any | None,
) -> AlgorithmEntry:
    """Resolve one built-in or explicit project-local algorithm entry."""
    if algorithm_entry is None:
        return get_algorithm(name)
    if not isinstance(algorithm_entry, AlgorithmEntry):
        raise TypeError(
            "Config module variable algorithm_entry must be an AlgorithmEntry."
        )
    if not isinstance(name, str) or _PROJECT_ALGORITHM_NAME.fullmatch(name) is None:
        raise ValueError(
            "A project-local config.algorithm must match "
            "'[a-z][a-z0-9_-]*'."
        )
    if name != algorithm_entry.name:
        raise ValueError(
            "Project-local algorithm_entry.name must exactly match "
            f"config.algorithm: {algorithm_entry.name!r} != {name!r}."
        )
    if name in ALGORITHMS:
        raise ValueError(
            f"Project-local algorithm_entry cannot replace built-in name {name!r}. "
            "Choose a unique config.algorithm."
        )
    for field_name in (
        "config_type",
        "build",
        "load_policy",
        "decode_policy_config",
    ):
        value = getattr(algorithm_entry, field_name)
        qualified_name = getattr(value, "__qualname__", "")
        module = getattr(value, "__module__", "")
        if not module or not qualified_name or "<locals>" in qualified_name:
            raise TypeError(
                f"Project-local algorithm_entry.{field_name} must be defined "
                "at module level so its source can be reproduced."
            )
    return algorithm_entry
