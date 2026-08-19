"""Tests for exact built-in algorithm selection."""

import pytest

from sageflex.algorithms import (
    AlgorithmCapabilities,
    AlgorithmDefinition,
    BaseTrainingConfig,
)
from sageflex.algorithms.catalog import (
    ALGORITHMS,
    get_builtin_algorithm_definition,
    resolve_algorithm_definition,
)


def _build(config, env):
    del config, env


def _load_policy(artifact, metadata):
    del artifact, metadata


def _decode_policy_config(type_name, fields):
    del type_name, fields


PROJECT_DEFINITION = AlgorithmDefinition(
    name="project_actor_critic",
    config_class=BaseTrainingConfig,
    capabilities=AlgorithmCapabilities(
        action_types=("continuous",),
        observation_rank=1,
        action_rank=1,
        requires_homogeneous_observations=True,
        requires_homogeneous_actions=True,
    ),
    build_learner=_build,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
)


def test_catalog_keys_are_the_definition_names() -> None:
    assert tuple(ALGORITHMS) == (
        "ippo",
        "mappo",
        "prdl-ippo",
        "prdl-mappo",
        "qmix",
        "prdl-qmix",
        "differentiable_hems",
        "gradma",
        "prdl-gradma",
        "gradmap",
        "prdl-gradmap",
    )
    assert all(
        name == definition.name
        for name, definition in ALGORITHMS.items()
    )


def test_catalog_is_immutable_and_uses_exact_names() -> None:
    with pytest.raises(TypeError):
        ALGORITHMS["new"] = ALGORITHMS["ippo"]

    for name in ("IPPO", " ippo", "ippo ", "unknown"):
        with pytest.raises(ValueError, match="Available algorithms"):
            get_builtin_algorithm_definition(name)


def test_project_definition_is_explicit_unique_and_name_matched() -> None:
    assert (
        resolve_algorithm_definition(PROJECT_DEFINITION.name, PROJECT_DEFINITION)
        is PROJECT_DEFINITION
    )
    with pytest.raises(ValueError, match="exactly match"):
        resolve_algorithm_definition("another_name", PROJECT_DEFINITION)
    with pytest.raises(ValueError, match="cannot replace built-in"):
        resolve_algorithm_definition("ippo", PROJECT_DEFINITION.__class__(
            name="ippo",
            config_class=PROJECT_DEFINITION.config_class,
            capabilities=PROJECT_DEFINITION.capabilities,
            build_learner=PROJECT_DEFINITION.build_learner,
            load_policy=PROJECT_DEFINITION.load_policy,
            decode_policy_config=PROJECT_DEFINITION.decode_policy_config,
        ))
