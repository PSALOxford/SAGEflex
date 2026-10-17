"""Focused tests for public agent/device row mappings."""

from sageflex.env_tools import builder


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import (
    AgentDeviceMapping,
)
from sageflex.devices import DEVICE_SPECS
from sageflex.envs.hems import HEMS
from sageflex.env_tools.spaces import Box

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
    np.testing.assert_array_equal(mapping.agent_controllable_device_indices[0], [0, 2])
    np.testing.assert_array_equal(mapping.agent_controllable_device_indices[1], [4])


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


def test_mapping_transforms_compile_with_static_selected_indices(
    mapping: AgentDeviceMapping,
):
    selected_indices = mapping.controllable_device_indices

    @jax.jit
    def transform(agent_values, selected_device_values):
        gathered = mapping.agent_values_to_devices(
            agent_values,
            device_indices=selected_indices,
        )
        summed = mapping.sum_device_values_to_agents(
            selected_device_values,
            device_indices=selected_indices,
        )
        return gathered, summed

    gathered, summed = transform(
        jnp.asarray([[1.0], [2.0]], dtype=jnp.float32),
        jnp.asarray([[1.0], [3.0], [5.0]], dtype=jnp.float32),
    )
    np.testing.assert_array_equal(gathered[:, 0], [1.0, 1.0, 2.0])
    np.testing.assert_array_equal(summed[:, 0], [4.0, 5.0])


class ScalarCommandHEMS(HEMS):
    """Test environment with one broadcast command per agent."""

    def define_action_spaces(self):
        return {agent: Box(-1.0, 1.0, (1,)) for agent in self.agents}

    def apply_actions(self, actions):
        return self.broadcast_agent_commands(actions)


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
    layout = builder.build_agent_device_layout(
        configs,
        "continuous",
        5,
        DEVICE_SPECS,
    )
    assert not hasattr(layout, "agent_device_indices")
    assert not hasattr(layout, "agent_controllable_device_indices")
    assert not hasattr(layout, "device_to_agent")
    monkeypatch.setattr(
        builder,
        "build_agent_device_layout",
        lambda *_args: layout,
    )
    env = ScalarCommandHEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs, episode_length=4),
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
    mapped_actions = jax.jit(lambda values: env.apply_actions(values))(actions)
    np.testing.assert_array_equal(
        mapped_actions,
        np.asarray([0.25, 0.25, -0.5], dtype=np.float32),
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


def test_standard_action_mapping_uses_controllable_component_order():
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
        environment_parameters=_params(),
        episode_provider=_provider_for(configs, episode_length=4),
    )
    mapped = env.apply_actions(
        {
            "alpha": jnp.asarray([0.1, 0.2], dtype=jnp.float32),
            "beta": jnp.asarray([0.3], dtype=jnp.float32),
        }
    )
    np.testing.assert_array_equal(
        mapped,
        np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
    )
