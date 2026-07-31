"""Runtime checks for the frozen Phase 0 environment shape signatures."""

from dataclasses import fields
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from .test_distnet_env import (
    _reset_env as reset_distnet,
    _step_env as step_distnet,
    _two_agent_battery_env as build_distnet,
)
from .test_env_base import (
    _reset_env as reset_hems,
    _step_env as step_hems,
    _two_agent_battery_env as build_hems,
)


SIGNATURE_PATH = (
    Path(__file__).parents[3]
    / "benchmarks"
    / "architecture"
    / "contracts"
    / "phase0_shape_signatures.json"
)


@pytest.mark.parametrize(
    ("case_name", "build_env", "reset_env", "step_env"),
    [
        ("two_node_hems", build_hems, reset_hems, step_hems),
        ("two_node_distnet", build_distnet, reset_distnet, step_distnet),
    ],
)
def test_phase_zero_shape_signatures_match_runtime(
    case_name,
    build_env,
    reset_env,
    step_env,
):
    expected = json.loads(SIGNATURE_PATH.read_text())["cases"][case_name]
    env = build_env()
    observations, state = reset_env(env, jax.random.PRNGKey(0))
    actions = {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }
    _, next_state, rewards, dones, infos = step_env(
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
        observation = np.asarray(observations[agent])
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
    assert set(rewards) == set(env.agents)
    for reward in rewards.values():
        value = np.asarray(reward)
        assert value.dtype.name == reward_spec["dtype"]
        assert list(value.shape) == reward_spec["shape_by_agent"]

    done_spec = expected["step"]["done"]
    assert set(dones) == {*env.agents, "__all__"}
    for done in dones.values():
        value = np.asarray(done)
        assert value.dtype.name == done_spec["dtype"]
        assert list(value.shape) == done_spec["shape"]
    assert list(infos) == expected["step"]["info_sections"]
