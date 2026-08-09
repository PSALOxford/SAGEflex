"""Tests for exact built-in algorithm selection."""

import pytest

from sageflex.algorithms import (
    AlgorithmCapabilities,
    AlgorithmEntry,
    BaseTrainingConfig,
)
from sageflex.algorithms.catalog import (
    ALGORITHMS,
    get_algorithm,
    resolve_algorithm_entry,
)


def _build(config, env):
    del config, env


def _load_policy(artifact, metadata):
    del artifact, metadata


def _decode_policy_config(type_name, fields):
    del type_name, fields


PROJECT_ENTRY = AlgorithmEntry(
    name="project_actor_critic",
    config_type=BaseTrainingConfig,
    capabilities=AlgorithmCapabilities(
        action_types=("continuous",),
        observation_rank=1,
        action_rank=1,
        homogeneous_observations=True,
        homogeneous_actions=True,
    ),
    build=_build,
    load_policy=_load_policy,
    decode_policy_config=_decode_policy_config,
)


def test_catalog_keys_are_the_entry_names() -> None:
    assert tuple(ALGORITHMS) == (
        "ippo",
        "mappo",
        "prdl-ippo",
        "prdl-mappo",
        "qmix",
        "prdl-qmix",
        "differentiable_hems",
    )
    assert all(name == entry.name for name, entry in ALGORITHMS.items())


def test_catalog_is_immutable_and_uses_exact_names() -> None:
    with pytest.raises(TypeError):
        ALGORITHMS["new"] = ALGORITHMS["ippo"]

    for name in ("IPPO", " ippo", "ippo ", "unknown"):
        with pytest.raises(ValueError, match="Available algorithms"):
            get_algorithm(name)


def test_project_entry_is_explicit_unique_and_name_matched() -> None:
    assert (
        resolve_algorithm_entry(PROJECT_ENTRY.name, PROJECT_ENTRY)
        is PROJECT_ENTRY
    )
    with pytest.raises(ValueError, match="exactly match"):
        resolve_algorithm_entry("another_name", PROJECT_ENTRY)
    with pytest.raises(ValueError, match="cannot replace built-in"):
        resolve_algorithm_entry("ippo", PROJECT_ENTRY.__class__(
            name="ippo",
            config_type=PROJECT_ENTRY.config_type,
            capabilities=PROJECT_ENTRY.capabilities,
            build=PROJECT_ENTRY.build,
            load_policy=PROJECT_ENTRY.load_policy,
            decode_policy_config=PROJECT_ENTRY.decode_policy_config,
        ))
