"""Focused tests for public agent/device row mappings."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import (
    DEFAULT_ENV_LOGIC,
    AgentDeviceMapping,
)
from sageflex.envs.hems import HEMS
from sageflex.jaxmarl_util.spaces import Box

from .test_env_base import (
    _battery_cfg,
    _demand_cfg,
    _episode_step,
    _params,
    _provider_for,
    _solar_cfg,
)


@pytest.fixture
def mapping() -> AgentDeviceMapping:
    return AgentDeviceMapping(
        agent_names=("alpha", "beta"),
        device_to_agent=(0, 0, 0, 1, 1),
        controllable_device_indices=(0, 2, 4),
    )


def test_mapping_derives_all_reverse_indices_from_two_sources(
    mapping: AgentDeviceMapping,
):
    assert mapping.device_to_agent.dtype == jnp.int32
    assert mapping.controllable_device_indices.dtype == jnp.int32
    assert mapping.device_to_controllable_position.dtype == jnp.int32
    assert mapping.controllable_to_agent.dtype == jnp.int32
    np.testing.assert_array_equal(mapping.device_to_agent, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(mapping.controllable_device_indices, [0, 2, 4])
    np.testing.assert_array_equal(
        mapping.device_to_controllable_position,
        [0, -1, 1, -1, 2],
    )
    np.testing.assert_array_equal(mapping.controllable_to_agent, [0, 0, 1])
    np.testing.assert_array_equal(mapping.agent_device_indices[0], [0, 1, 2])
    np.testing.assert_array_equal(mapping.agent_device_indices[1], [3, 4])
    np.testing.assert_array_equal(mapping.agent_controllable_positions[0], [0, 1])
    np.testing.assert_array_equal(mapping.agent_controllable_positions[1], [2])
    np.testing.assert_array_equal(
        mapping.agent_controllable_device_indices[0], [0, 2]
    )
    np.testing.assert_array_equal(
        mapping.agent_controllable_device_indices[1], [4]
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "agent_names": ("alpha", "beta"),
                "device_to_agent": (0, 2),
                "controllable_device_indices": (0, 1),
            },
            "invalid agent index",
        ),
        (
            {
                "agent_names": ("alpha", "beta"),
                "device_to_agent": (0, 1),
                "controllable_device_indices": (0, 0),
            },
            "unique valid device rows",
        ),
        (
            {
                "agent_names": ("alpha", "beta"),
                "device_to_agent": (0, 1),
                "controllable_device_indices": (0,),
            },
            "Every agent must own at least one controllable device",
        ),
    ],
)
def test_mapping_rejects_inconsistent_source_indices(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AgentDeviceMapping(**kwargs)


def test_agent_dict_stack_and_array_split_are_exact_float32_inverses(
    mapping: AgentDeviceMapping,
):
    values = {
        "beta": np.asarray([[5, 6], [7, 8]], dtype=np.float32),
        "alpha": np.asarray([[1, 2], [3, 4]], dtype=np.float32),
    }
    stacked = mapping.stack_agent_dict(values)

    assert stacked.shape == (2, 2, 2)
    assert stacked.dtype == jnp.float32
    np.testing.assert_array_equal(stacked[0], values["alpha"])
    np.testing.assert_array_equal(stacked[1], values["beta"])

    restored = mapping.agent_array_to_dict(stacked)
    assert tuple(restored) == ("alpha", "beta")
    np.testing.assert_array_equal(restored["alpha"], values["alpha"])
    np.testing.assert_array_equal(restored["beta"], values["beta"])


def test_agent_dict_and_array_boundaries_reject_invalid_shapes_and_keys(
    mapping: AgentDeviceMapping,
):
    with pytest.raises(ValueError, match="Agent keys"):
        mapping.stack_agent_dict({"alpha": jnp.zeros((1,), dtype=jnp.float32)})
    with pytest.raises(ValueError, match="same shape"):
        mapping.stack_agent_dict(
            {
                "alpha": jnp.zeros((1,), dtype=jnp.float32),
                "beta": jnp.zeros((2,), dtype=jnp.float32),
            }
        )
    with pytest.raises(ValueError, match="dtype float32"):
        mapping.agent_array_to_dict(jnp.ones((2, 1), dtype=jnp.int32))
    with pytest.raises(ValueError, match="explicit float32 array"):
        mapping.stack_agent_dict(
            {
                "alpha": np.zeros((1,), dtype=np.float64),
                "beta": np.zeros((1,), dtype=np.float64),
            }
        )
    with pytest.raises(ValueError, match="dtype float32"):
        mapping.agent_array_to_dict(
            np.ones((2, 1), dtype=np.float64)
        )
    with pytest.raises(ValueError, match="leading shape"):
        mapping.agent_array_to_dict(jnp.ones((3, 1), dtype=jnp.float32))


def test_agent_gather_supports_all_selected_and_empty_device_rows(
    mapping: AgentDeviceMapping,
):
    agent_values = jnp.asarray(
        [[1.0, 10.0], [2.0, 20.0]],
        dtype=jnp.float32,
    )
    np.testing.assert_array_equal(
        mapping.agent_values_to_devices(agent_values),
        np.asarray(
            [
                [1.0, 10.0],
                [1.0, 10.0],
                [1.0, 10.0],
                [2.0, 20.0],
                [2.0, 20.0],
            ],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        mapping.agent_values_to_devices(
            agent_values,
            device_indices=jnp.asarray([1, 4], dtype=jnp.int32),
        ),
        np.asarray([[1.0, 10.0], [2.0, 20.0]], dtype=np.float32),
    )
    empty = mapping.agent_values_to_devices(
        agent_values,
        device_indices=jnp.empty((0,), dtype=jnp.int32),
    )
    assert empty.shape == (0, 2)
    assert empty.dtype == jnp.float32


def test_device_scatter_sum_supports_trailing_axes_and_selected_rows(
    mapping: AgentDeviceMapping,
):
    device_values = jnp.arange(10, dtype=jnp.float32).reshape((5, 2))
    np.testing.assert_array_equal(
        mapping.sum_device_values_to_agents(device_values),
        np.asarray([[6.0, 9.0], [14.0, 16.0]], dtype=np.float32),
    )
    selected = mapping.sum_device_values_to_agents(
        jnp.asarray([[3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32),
        device_indices=jnp.asarray([0, 2], dtype=jnp.int32),
    )
    np.testing.assert_array_equal(
        selected,
        np.asarray([[8.0, 10.0], [0.0, 0.0]], dtype=np.float32),
    )
    empty = mapping.sum_device_values_to_agents(
        jnp.empty((0, 2), dtype=jnp.float32),
        device_indices=jnp.empty((0,), dtype=jnp.int32),
    )
    np.testing.assert_array_equal(empty, np.zeros((2, 2), dtype=np.float32))


@pytest.mark.parametrize(
    "device_indices",
    [
        jnp.asarray([0], dtype=jnp.float32),
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([0, 0], dtype=jnp.int32),
        jnp.asarray([5], dtype=jnp.int32),
        np.asarray([0], dtype=np.int64),
    ],
)
def test_selected_device_indices_are_strictly_validated(
    mapping: AgentDeviceMapping,
    device_indices,
):
    with pytest.raises(ValueError, match="device_indices"):
        mapping.agent_values_to_devices(
            jnp.ones((2, 1), dtype=jnp.float32),
            device_indices=device_indices,
        )


def test_action_buffer_and_scalar_agent_broadcast_are_exact(
    mapping: AgentDeviceMapping,
):
    controllable_actions = jnp.asarray(
        [[0.25], [0.5], [-0.75]], dtype=jnp.float32
    )
    np.testing.assert_array_equal(
        mapping.controllable_actions_to_device_buffer(controllable_actions),
        np.asarray([[0.25], [0.0], [0.5], [0.0], [-0.75]], dtype=np.float32),
    )
    broadcast = mapping.broadcast_agent_commands(
        {
            "alpha": jnp.asarray([0.4], dtype=jnp.float32),
            "beta": jnp.asarray([-0.2], dtype=jnp.float32),
        }
    )
    np.testing.assert_array_equal(
        broadcast,
        np.asarray([[0.4], [0.0], [0.4], [0.0], [-0.2]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match=r"shape \(3, 1\)"):
        mapping.controllable_actions_to_device_buffer(
            jnp.ones((3,), dtype=jnp.float32)
        )
    with pytest.raises(ValueError, match="dtype float32"):
        mapping.controllable_actions_to_device_buffer(
            np.ones((3, 1), dtype=np.float64)
        )
    with pytest.raises(ValueError, match=r"shape \(1,\)"):
        mapping.broadcast_agent_commands(
            {
                "alpha": jnp.ones((2,), dtype=jnp.float32),
                "beta": jnp.ones((2,), dtype=jnp.float32),
            }
        )


def test_mapping_transforms_compile_with_static_selected_indices(
    mapping: AgentDeviceMapping,
):
    selected_indices = mapping.controllable_device_indices

    @jax.jit
    def transform(agent_values, selected_device_values, alpha, beta):
        gathered = mapping.agent_values_to_devices(
            agent_values,
            device_indices=selected_indices,
        )
        summed = mapping.sum_device_values_to_agents(
            selected_device_values,
            device_indices=selected_indices,
        )
        actions = mapping.broadcast_agent_commands(
            {"alpha": alpha, "beta": beta}
        )
        return gathered, summed, actions

    gathered, summed, actions = transform(
        jnp.asarray([[1.0], [2.0]], dtype=jnp.float32),
        jnp.asarray([[1.0], [3.0], [5.0]], dtype=jnp.float32),
        jnp.asarray([0.25], dtype=jnp.float32),
        jnp.asarray([-0.5], dtype=jnp.float32),
    )
    np.testing.assert_array_equal(gathered[:, 0], [1.0, 1.0, 2.0])
    np.testing.assert_array_equal(summed[:, 0], [4.0, 5.0])
    np.testing.assert_array_equal(actions[:, 0], [0.25, 0.0, 0.25, 0.0, -0.5])


def _scalar_action_spaces(env):
    return {agent: Box(-1.0, 1.0, (1,)) for agent in env.agents}


def _broadcast_actions(env, actions):
    return env.mapping.broadcast_agent_commands(actions)


def test_environment_exposes_one_mapping_index_source_and_uses_it_under_jit(
    monkeypatch,
):
    configs = [
        {
            "agent_name": "alpha",
            "devices": [
                _battery_cfg(device_name="battery_a"),
                _demand_cfg(device_name="demand_a"),
                _battery_cfg(device_name="battery_b"),
            ],
        },
        {
            "agent_name": "beta",
            "devices": [
                _solar_cfg(device_name="solar_b"),
                _battery_cfg(device_name="battery_c"),
            ],
        },
    ]
    logic = replace(
        DEFAULT_ENV_LOGIC,
        action_spaces=_scalar_action_spaces,
        map_actions=_broadcast_actions,
    )
    layout = HEMS._process_agent_configs(
        configs,
        "continuous",
        5,
        logic.device_specs,
    )
    assert not hasattr(layout, "agent_device_indices")
    assert not hasattr(layout, "agent_controllable_device_indices")
    assert not hasattr(layout, "device_to_agent")
    monkeypatch.setattr(
        HEMS,
        "_process_agent_configs",
        staticmethod(lambda *_args: layout),
    )
    env = HEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        env_params=_params(),
        episode_provider=_provider_for(configs, episode_length=4),
        env_logic=logic,
    )

    assert env.mapping is layout.mapping
    assert env.device_to_agent is env.mapping.device_to_agent
    assert env.controllable_indices is env.mapping.controllable_device_indices
    assert env.agent_device_indices_jax is env.mapping.agent_device_indices
    assert (
        env.agent_controllable_device_indices_jax
        is env.mapping.agent_controllable_device_indices
    )
    assert env.controllable_indices_list == (0, 2, 4)
    assert env.agent_device_indices == ((0, 1, 2), (3, 4))
    assert env.agent_controllable_device_indices == ((0, 2), (4,))
    assert env.agent_action_dims == (2, 1)
    np.testing.assert_array_equal(env.mapping.device_to_agent, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(env.mapping.controllable_device_indices, [0, 2, 4])

    actions = {
        "alpha": jnp.asarray([0.25], dtype=jnp.float32),
        "beta": jnp.asarray([-0.5], dtype=jnp.float32),
    }
    mapped_actions = jax.jit(
        lambda values: env._agent_actions_to_device_actions(values)
    )(actions)
    np.testing.assert_array_equal(
        mapped_actions[:, 0],
        np.asarray([0.25, 0.0, 0.25, 0.0, -0.5], dtype=np.float32),
    )

    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    next_state, time_step = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        _episode_step(env.episode_provider, 1),
    )
    assert int(next_state.t) == 1
    assert set(time_step.rewards) == {"alpha", "beta"}


def test_device_construction_rejects_controllable_order_mismatch(monkeypatch):
    configs = [
        {
            "agent_name": "alpha",
            "devices": [
                _battery_cfg(device_name="battery_a"),
                _demand_cfg(device_name="demand_a"),
                _battery_cfg(device_name="battery_b"),
            ],
        },
        {
            "agent_name": "beta",
            "devices": [_battery_cfg(device_name="battery_c")],
        },
    ]
    layout = HEMS._process_agent_configs(
        configs,
        "continuous",
        5,
        DEFAULT_ENV_LOGIC.device_specs,
    )
    mismatched_mapping = AgentDeviceMapping(
        agent_names=layout.mapping.agent_names,
        device_to_agent=layout.mapping.device_to_agent,
        controllable_device_indices=(2, 0, 3),
    )
    mismatched_layout = replace(layout, mapping=mismatched_mapping)
    monkeypatch.setattr(
        HEMS,
        "_process_agent_configs",
        staticmethod(lambda *_args: mismatched_layout),
    )

    with pytest.raises(ValueError, match="controllable device order"):
        HEMS(
            agent_configs=configs,
            hours=4,
            dt=1.0,
            env_params=_params(),
            episode_provider=_provider_for(configs, episode_length=4),
        )


def test_standard_action_mapping_uses_the_same_controllable_buffer_order():
    configs = [
        {
            "agent_name": "alpha",
            "devices": [
                _battery_cfg(device_name="battery_a"),
                _demand_cfg(device_name="demand_a"),
                _battery_cfg(device_name="battery_b"),
            ],
        },
        {
            "agent_name": "beta",
            "devices": [_battery_cfg(device_name="battery_c")],
        },
    ]
    env = HEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        env_params=_params(),
        episode_provider=_provider_for(configs, episode_length=4),
    )
    mapped = env.standard_map_actions(
        {
            "alpha": jnp.asarray([0.1, 0.2], dtype=jnp.float32),
            "beta": jnp.asarray([0.3], dtype=jnp.float32),
        }
    )
    np.testing.assert_array_equal(
        mapped[:, 0],
        np.asarray([0.1, 0.0, 0.2, 0.3], dtype=np.float32),
    )
