"""Runtime checks for the accepted Phase 2 transition shape signatures."""

from dataclasses import fields
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .test_distnet_env import (
    _reset_env as reset_distnet,
    _step as step_distnet,
    _two_agent_battery_env as build_distnet,
)
from .test_env_base import (
    _reset_env as reset_hems,
    _step as step_hems,
    _two_agent_battery_env as build_hems,
)


SIGNATURE_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "architecture"
    / "contracts"
    / "phase2_shape_signatures.json"
)


@pytest.mark.parametrize(
    ("case_name", "build_env", "reset_env", "step_fn"),
    [
        ("two_node_hems", build_hems, reset_hems, step_hems),
        ("two_node_distnet", build_distnet, reset_distnet, step_distnet),
    ],
)
def test_phase_two_shape_signatures_match_runtime(
    case_name,
    build_env,
    reset_env,
    step_fn,
):
    expected = json.loads(SIGNATURE_PATH.read_text())["cases"][case_name]
    env = build_env()
    state, reset_time_step = reset_env(env, jax.random.PRNGKey(0))
    actions = {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }
    next_state, time_step = step_fn(
        env,
        jax.random.PRNGKey(1),
        state,
        actions,
    )

    assert (env.num_agents, env.num_devices, env.num_controllable_devices) == (
        expected["A"],
        expected["D"],
        expected["C"],
    )
    for agent, observation_spec in expected["reset_observations"].items():
        observation = np.asarray(reset_time_step.observations[agent])
        assert observation.dtype.name == observation_spec["dtype"]
        assert list(observation.shape) == observation_spec["shape"]

    state_spec = expected["state"]
    scalar_float_fields = state_spec.get(
        "scalar_float32_fields",
        state_spec.get("scalar_network_fields", []),
    )
    expected_state_fields = {
        *state_spec["scalar_int_fields"],
        *state_spec["device_float32_fields"],
        *state_spec["agent_float32_fields"],
        *scalar_float_fields,
        "user_state",
    }
    assert {field.name for field in fields(state)} == expected_state_fields

    for field_name in state_spec["scalar_int_fields"]:
        value = np.asarray(getattr(state, field_name))
        assert value.dtype.name == state_spec["scalar_int_dtype"]
        assert value.shape == ()
    for field_name in state_spec["device_float32_fields"]:
        value = np.asarray(getattr(state, field_name))
        assert value.dtype == np.float32
        assert value.shape == (expected["D"],)
    for field_name in state_spec["agent_float32_fields"]:
        value = np.asarray(getattr(state, field_name))
        assert value.dtype == np.float32
        assert value.shape == (expected["A"],)

    dtype_overrides = state_spec.get("scalar_network_dtypes", {})
    for field_name in scalar_float_fields:
        expected_dtype = dtype_overrides.get(
            field_name,
            dtype_overrides.get("default", "float32"),
        )
        value = np.asarray(getattr(state, field_name))
        assert value.dtype.name == expected_dtype
        assert value.shape == ()

    user_state_spec = state_spec["user_state"]
    assert user_state_spec["pytree"] == "empty_tuple"
    assert state.user_state == ()
    assert len(jax.tree.leaves(state.user_state)) == user_state_spec["leaves"]
    assert jax.tree.structure(next_state) == jax.tree.structure(state)

    reward_spec = expected["step"]["reward"]
    assert set(time_step.rewards) == set(env.agents)
    for reward in time_step.rewards.values():
        value = np.asarray(reward)
        assert value.dtype.name == reward_spec["dtype"]
        assert list(value.shape) == reward_spec["shape_by_agent"]

    global_spec = expected["step"]["global_observation"]
    global_observation = np.asarray(time_step.global_observation)
    assert global_observation.dtype.name == global_spec["dtype"]
    assert list(global_observation.shape) == global_spec["shape"]
    np.testing.assert_array_equal(
        global_observation,
        np.concatenate(
            [np.asarray(time_step.observations[agent]) for agent in env.agents]
        ),
    )

    flag_spec = expected["step"]["flags"]
    for flag in (time_step.first, time_step.terminated, time_step.truncated):
        value = np.asarray(flag)
        assert value.dtype.name == flag_spec["dtype"]
        assert list(value.shape) == flag_spec["shape"]
    discount = np.asarray(time_step.discount)
    assert discount.dtype.name == expected["step"]["discount"]["dtype"]
    assert list(discount.shape) == expected["step"]["discount"]["shape"]
    agent_cost = np.asarray(time_step.costs.normalised_agent)
    assert agent_cost.dtype.name == expected["step"]["agent_cost"]["dtype"]
    assert list(agent_cost.shape) == expected["step"]["agent_cost"]["shape"]
