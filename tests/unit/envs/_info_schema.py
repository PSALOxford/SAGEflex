"""Shared assertions for the standard SAGEflex env info schema."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _assert_finite_numeric(value: object, label: str) -> np.ndarray:
    array = np.asarray(value)
    assert np.all(np.isfinite(array)), f"{label} contains non-finite values: {value!r}"
    return array


def _assert_scalar_like(value: object, label: str) -> None:
    array = _assert_finite_numeric(value, label)
    assert array.size == 1, f"{label} must be scalar-like, got shape {array.shape}"


def _assert_agent_vector(value: object, expected_size: int, label: str) -> None:
    array = _assert_finite_numeric(value, label)
    assert array.shape == (expected_size,), (
        f"{label} must have shape ({expected_size},), got {array.shape}"
    )


def assert_standard_info_schema(env: object, infos: Mapping[str, object]) -> None:
    """Assert that *infos* matches the current standard step-env payload contract."""
    assert isinstance(infos, Mapping), f"infos must be a mapping, got {type(infos).__name__}"
    assert set(infos) == {"normalised", "original", "margins"}

    normalised = infos["normalised"]
    original = infos["original"]
    assert isinstance(normalised, Mapping)
    assert isinstance(original, Mapping)

    assert set(normalised) == {
        "agent_costs",
        "agent_constraints",
        "global_cost_extra",
        "global_constraints",
    }
    assert set(original) == {
        "agent_costs_GBP",
        "agent_constraints",
        "global_cost_extra_GBP",
        "global_constraints",
    }

    _assert_agent_vector(normalised["agent_costs"], env.num_agents, "normalised.agent_costs")
    _assert_scalar_like(normalised["global_cost_extra"], "normalised.global_cost_extra")

    normalised_agent_constraints = normalised["agent_constraints"]
    normalised_global_constraints = normalised["global_constraints"]
    assert isinstance(normalised_agent_constraints, Mapping)
    assert isinstance(normalised_global_constraints, Mapping)
    assert set(normalised_agent_constraints) == set(env.agent_constraint_names)
    assert set(normalised_global_constraints) == set(env.global_constraint_names)

    for name in env.agent_constraint_names:
        _assert_agent_vector(
            normalised_agent_constraints[name],
            env.num_agents,
            f"normalised.agent_constraints[{name!r}]",
        )
    for name in env.global_constraint_names:
        _assert_scalar_like(
            normalised_global_constraints[name],
            f"normalised.global_constraints[{name!r}]",
        )

    _assert_agent_vector(original["agent_costs_GBP"], env.num_agents, "original.agent_costs_GBP")
    _assert_scalar_like(original["global_cost_extra_GBP"], "original.global_cost_extra_GBP")

    original_agent_constraints = original["agent_constraints"]
    original_global_constraints = original["global_constraints"]
    assert isinstance(original_agent_constraints, Mapping)
    assert isinstance(original_global_constraints, Mapping)
    assert len(original_agent_constraints) == len(env.agent_constraint_names)
    assert len(original_global_constraints) == len(env.global_constraint_names)

    for name, value in original_agent_constraints.items():
        assert isinstance(name, str)
        _assert_agent_vector(
            value,
            env.num_agents,
            f"original.agent_constraints[{name!r}]",
        )
    for name, value in original_global_constraints.items():
        assert isinstance(name, str)
        _assert_scalar_like(
            value,
            f"original.global_constraints[{name!r}]",
        )

    margins = infos["margins"]
    assert set(margins) == {"normalised", "original", "applicability"}
    for section in margins.values():
        assert set(section) == {"agent_constraints", "global_constraints"}

    normalised_margins = margins["normalised"]
    original_margins = margins["original"]
    applicability = margins["applicability"]
    assert set(normalised_margins["agent_constraints"]) == set(
        env.agent_constraint_names
    )
    assert set(normalised_margins["global_constraints"]) == set(
        env.global_constraint_names
    )
    assert set(applicability["agent_constraints"]) == set(
        env.agent_constraint_names
    )
    assert set(applicability["global_constraints"]) == set(
        env.global_constraint_names
    )
    for name, value in normalised_margins["agent_constraints"].items():
        _assert_agent_vector(value, env.num_agents, f"margin.normalised[{name!r}]")
    for name, value in original_margins["agent_constraints"].items():
        _assert_agent_vector(value, env.num_agents, f"margin.original[{name!r}]")
    for name, value in normalised_margins["global_constraints"].items():
        _assert_scalar_like(value, f"margin.normalised.global[{name!r}]")
    for name, value in original_margins["global_constraints"].items():
        _assert_scalar_like(value, f"margin.original.global[{name!r}]")
    for name, value in applicability["agent_constraints"].items():
        array = np.asarray(value)
        assert array.dtype == np.bool_
        assert array.shape == (env.num_agents,), name
    for name, value in applicability["global_constraints"].items():
        array = np.asarray(value)
        assert array.dtype == np.bool_
        assert array.shape == (), name
