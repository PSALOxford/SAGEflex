"""Explicit built-in algorithm mapping with exact-name lookup."""

import re
from types import MappingProxyType
from typing import Any

from .api import AlgorithmDefinition
from .differentiable_hems import DIFFERENTIABLE_HEMS_DEFINITION
from .gradma import GRADMA_DEFINITION, PRDL_GRADMA_DEFINITION
from .gradmap import GRADMAP_DEFINITION, PRDL_GRADMAP_DEFINITION
from .ippo import IPPO_DEFINITION, PRDL_IPPO_DEFINITION
from .mappo import MAPPO_DEFINITION, PRDL_MAPPO_DEFINITION
from .qmix import PRDL_QMIX_DEFINITION, QMIX_DEFINITION


ALGORITHMS = MappingProxyType(
    {
        IPPO_DEFINITION.name: IPPO_DEFINITION,
        MAPPO_DEFINITION.name: MAPPO_DEFINITION,
        PRDL_IPPO_DEFINITION.name: PRDL_IPPO_DEFINITION,
        PRDL_MAPPO_DEFINITION.name: PRDL_MAPPO_DEFINITION,
        QMIX_DEFINITION.name: QMIX_DEFINITION,
        PRDL_QMIX_DEFINITION.name: PRDL_QMIX_DEFINITION,
        DIFFERENTIABLE_HEMS_DEFINITION.name: DIFFERENTIABLE_HEMS_DEFINITION,
        GRADMA_DEFINITION.name: GRADMA_DEFINITION,
        PRDL_GRADMA_DEFINITION.name: PRDL_GRADMA_DEFINITION,
        GRADMAP_DEFINITION.name: GRADMAP_DEFINITION,
        PRDL_GRADMAP_DEFINITION.name: PRDL_GRADMAP_DEFINITION,
    }
)

_PROJECT_ALGORITHM_NAME = re.compile(r"[a-z][a-z0-9_-]*")


def get_builtin_algorithm_definition(name: str) -> AlgorithmDefinition:
    """Return one exact built-in definition or list every available name."""
    if not isinstance(name, str) or name not in ALGORITHMS:
        available = ", ".join(ALGORITHMS)
        raise ValueError(
            f"Unknown algorithm={name!r}. Available algorithms: {available}."
        )
    return ALGORITHMS[name]


def resolve_algorithm_definition(
    name: Any,
    algorithm_definition: Any | None,
) -> AlgorithmDefinition:
    """Resolve one built-in or explicit project-local algorithm definition."""
    if algorithm_definition is None:
        return get_builtin_algorithm_definition(name)
    if not isinstance(algorithm_definition, AlgorithmDefinition):
        raise TypeError(
            "Config module variable algorithm_definition must be an AlgorithmDefinition."
        )
    if not isinstance(name, str) or _PROJECT_ALGORITHM_NAME.fullmatch(name) is None:
        raise ValueError(
            "A project-local config.algorithm must match "
            "'[a-z][a-z0-9_-]*'."
        )
    if name != algorithm_definition.name:
        raise ValueError(
            "Project-local algorithm_definition.name must exactly match "
            f"config.algorithm: {algorithm_definition.name!r} != {name!r}."
        )
    if name in ALGORITHMS:
        raise ValueError(
            f"Project-local algorithm_definition cannot replace built-in name {name!r}. "
            "Choose a unique config.algorithm."
        )
    for field_name in (
        "config_class",
        "build_learner",
        "load_policy",
        "decode_policy_config",
    ):
        value = getattr(algorithm_definition, field_name)
        qualified_name = getattr(value, "__qualname__", "")
        module = getattr(value, "__module__", "")
        if not module or not qualified_name or "<locals>" in qualified_name:
            raise TypeError(
                f"Project-local algorithm_definition.{field_name} must be defined "
                "at module level so its source can be reproduced."
            )
    return algorithm_definition
