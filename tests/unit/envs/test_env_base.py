"""
Tests for the grouped-agent HEMS environment.

Covers grouped agent/device initialisation, reset/step interface, observation
shapes, info structure, and simple device physics checks.
"""

from sageflex.env_tools import builder


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.data.profile_schema import ProfileRequirement, resolve_profile_plan
from sageflex.devices import DEVICE_SPECS
from sageflex.devices.types import DeviceSpec
from sageflex.data.assignments import build_profile_requirements
from sageflex.envs.hems import HEMS, EnvironmentParameters
from sageflex.envs.grid_env import State
from sageflex.env_tools.interface import validate_env
from sageflex.envs.types import tree_specs
from sageflex.env_tools.spaces import MultiDiscrete
from sageflex.evaluation.rollouts import collect_rollout
from sageflex.viz_tools.rollout_plots import plot_rollout


OBS_DIM_PER_DEVICE = 8


class _ArrayEpisodeProvider(BaseEpisodeProvider):
    """Compact in-memory provider used by HEMS unit tests."""

    def __init__(
        self,
        *,
        num_agents: int,
        num_devices: int,
        episode_length: int,
        device_types: tuple[str, ...] | None = None,
        split_episode_count: int = 3,
    ) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.num_devices = num_devices
        self.episode_length = episode_length
        self.num_parallel_envs = 1
        self.split_episode_count = split_episode_count
        self.passive_net_max_abs_by_agent = np.full(
            (num_agents,), num_devices, dtype=np.float32
        )
        self.tariff_max_abs_by_agent = np.ones((num_agents,), dtype=np.float32)

        configured_types = device_types or ("battery",) * num_devices
        if len(configured_types) != num_devices:
            raise ValueError("device_types must contain one entry per device.")
        self.num_heat_pumps = configured_types.count("heat_pump")

        self.agent_layout = {
            "source_indices": np.arange(num_agents, dtype=np.int32),
            "source_ids": tuple(
                f"agent_{source_index}" for source_index in range(num_agents)
            ),
        }
        agent_shape = (1, num_agents, episode_length)
        self._batch = {
            "agent": {
                "import_price": jnp.full(agent_shape, 0.2, dtype=jnp.float32),
                "export_price": jnp.full(agent_shape, 0.1, dtype=jnp.float32),
            }
        }
        self.device_layouts = {}
        for device_type in ("demand", "solar", "heat_pump"):
            device_indices = np.asarray(
                [
                    device_index
                    for device_index, configured_type in enumerate(configured_types)
                    if configured_type == device_type
                ],
                dtype=np.int32,
            )
            if device_indices.size == 0:
                continue

            num_sources = int(device_indices.size)
            # Batch leaves are float32 (B, P_type, T).
            shape = (1, num_sources, episode_length)
            signal_name = {
                "demand": "demand",
                "solar": "solar",
                "heat_pump": "outdoor_temp",
            }[device_type]
            fill_value = 15.0 if device_type == "heat_pump" else 1.0
            type_batch = {signal_name: jnp.full(shape, fill_value, dtype=jnp.float32)}

            self._batch[device_type] = type_batch
            self.device_layouts[device_type] = {
                "device_indices": device_indices,
                "source_indices": np.arange(num_sources, dtype=np.int32),
                "profile_scales": np.ones(num_sources, dtype=np.float32),
                "source_ids": tuple(
                    f"{device_type}_{source_index}"
                    for source_index in range(num_sources)
                ),
            }

    def __iter__(self):
        return self

    def __next__(self):
        return self._batch

    def get_split_episode_count(self, split: str = "train") -> int:
        self._validate_split(split)
        return self.split_episode_count

    def get_episode_profiles(self, split_index: int, split: str = "test"):
        self._validate_split(split)
        if split_index < 0 or split_index >= self.split_episode_count:
            raise IndexError(split_index)
        return jax.tree.map(
            lambda values: np.asarray(values[0], dtype=np.float32),
            self._batch,
        )

    def get_normalization_stats(self, split: str | None = None):
        del split
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        agent_ones = jnp.ones((self.num_agents,), dtype=jnp.float32)
        outdoor_zeros = jnp.zeros((self.num_heat_pumps,), dtype=jnp.float32)
        outdoor_ones = jnp.ones((self.num_heat_pumps,), dtype=jnp.float32)
        return {
            "import_price_min": agent_zeros,
            "import_price_max": agent_ones,
            "export_price_min": agent_zeros,
            "export_price_max": agent_ones,
            "net_demand_min": agent_zeros,
            "net_demand_max": agent_ones,
            "outdoor_temp_min": outdoor_zeros,
            "outdoor_temp_max": outdoor_ones,
        }


def _provider(
    num_agents: int,
    num_devices: int,
    episode_length: int = 24,
    device_types: tuple[str, ...] | None = None,
    split_episode_count: int = 3,
) -> BaseEpisodeProvider:
    return _ArrayEpisodeProvider(
        num_agents=num_agents,
        num_devices=num_devices,
        episode_length=episode_length,
        device_types=device_types,
        split_episode_count=split_episode_count,
    )


def _provider_for(
    agent_configs: list[dict],
    episode_length: int = 24,
    split_episode_count: int = 3,
    device_specs: tuple[DeviceSpec, ...] = DEVICE_SPECS,
    network_requirements: tuple[ProfileRequirement, ...] = (),
) -> BaseEpisodeProvider:
    flat_devices = [
        (str(agent["agent_name"]), device)
        for agent in agent_configs
        for device in agent["devices"]
    ]
    provider = _provider(
        num_agents=len(agent_configs),
        num_devices=len(flat_devices),
        episode_length=episode_length,
        device_types=tuple(str(device["type"]) for _, device in flat_devices),
        split_episode_count=split_episode_count,
    )
    provider.agent_signature = tuple(
        str(agent["agent_name"]) for agent in agent_configs
    )
    provider.device_signature = tuple(
        (
            agent_name,
            str(device["device_name"]),
            str(device["type"]),
            float(device.get("peak_power_kW", 1.0)),
        )
        for agent_name, device in flat_devices
    )
    for device_type, layout in provider.device_layouts.items():
        layout["profile_scales"] = np.asarray(
            [
                float(device.get("peak_power_kW", 1.0))
                for _, device in flat_devices
                if device["type"] == device_type
            ],
            dtype=np.float32,
        )
    requirements = (
        *build_profile_requirements(agent_configs, device_specs),
        *network_requirements,
    )
    source_ids = {"agent": provider.agent_layout["source_ids"]}
    source_ids.update(
        {
            group_name: layout["source_ids"]
            for group_name, layout in provider.device_layouts.items()
        }
    )
    for requirement in network_requirements:
        group_name = requirement.schema.group
        num_sources = len(requirement.targets)
        source_ids[group_name] = tuple(
            f"{group_name}_{index}" for index in range(num_sources)
        )
        provider._batch[group_name] = {
            signal.name: jnp.ones((1, num_sources, episode_length), dtype=jnp.float32)
            for signal in requirement.schema.signals
        }
    provider.profile_plan = resolve_profile_plan(
        requirements,
        source_ids_by_group=source_ids,
        assignment_by_group={
            requirement.schema.group: "unique" for requirement in requirements
        },
        assignment_seed=0,
    )
    return provider


def _params(
    capacity_scale: float = 1.0,
    substation_import_limit: float = 10.0,
    substation_export_limit: float = 8.0,
    solver_failure_penalty: float = 0.0,
) -> EnvironmentParameters:
    return EnvironmentParameters(
        capacity_scale=capacity_scale,
        substation_import_limit=substation_import_limit,
        substation_export_limit=substation_export_limit,
        solver_failure_penalty=solver_failure_penalty,
    )


def _episode_step(
    provider: _ArrayEpisodeProvider,
    time_index: int,
) -> dict[str, dict[str, jax.Array]]:
    """Select one compact float32 ``(P_type,)`` step from the fake batch."""
    return {
        device_type: {
            signal_name: values[0, :, time_index]
            for signal_name, values in type_batch.items()
        }
        for device_type, type_batch in provider._batch.items()
    }


def _reset_env(env: HEMS, key: jax.Array):
    return env.reset(key, _episode_step(env.episode_provider, 0))


def _step(
    env: HEMS,
    key: jax.Array,
    state,
    actions: dict[str, jax.Array],
):
    # The terminal transition repeats the last valid data step explicitly.
    next_time_index = min(int(state.t) + 1, env.episode_length - 1)
    return env.step(
        key,
        state,
        actions,
        _episode_step(env.episode_provider, next_time_index),
    )


def _battery_cfg(
    capacity: float = 10.0,
    end_soc_target: float = 5.0,
    max_power: float = 5.0,
    device_name: str = "battery_main",
) -> dict:
    return {
        "type": "battery",
        "device_name": device_name,
        "capacity": capacity,
        "end_soc_target": end_soc_target,
        "max_power": max_power,
    }


def _hp_cfg(theta_r: float = 21.0, p_rated: float = 4.0) -> dict:
    return {
        "type": "heat_pump",
        "device_name": "heat_pump_main",
        "theta_r": theta_r,
        "p_rated": p_rated,
    }


def _demand_cfg(
    device_name: str = "demand_main",
    peak_power_kW: float = 4.0,
) -> dict:
    return {
        "type": "demand",
        "device_name": device_name,
        "peak_power_kW": peak_power_kW,
    }


def _solar_cfg(
    device_name: str = "solar_main",
    peak_power_kW: float = 3.0,
) -> dict:
    return {
        "type": "solar",
        "device_name": device_name,
        "peak_power_kW": peak_power_kW,
    }


def _single_agent_env(
    n_batteries: int = 1,
    environment_parameters: EnvironmentParameters | None = None,
    **kwargs,
) -> HEMS:
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                _battery_cfg(device_name=f"battery_{index}")
                for index in range(n_batteries)
            ],
        }
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=(
            _params() if environment_parameters is None else environment_parameters
        ),
        episode_provider=_provider_for(
            configs,
            network_requirements=getattr(
                kwargs.get("network"), "profile_requirements", ()
            ),
        ),
        **kwargs,
    )
    return env


def _two_agent_battery_env() -> HEMS:
    configs = [
        {"agent_name": "home_0", "devices": [_battery_cfg(capacity=10.0)]},
        {"agent_name": "home_1", "devices": [_battery_cfg(capacity=8.0)]},
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    return env


def test_decimal_timestep_with_integral_horizon_is_valid() -> None:
    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = HEMS(
        agent_configs=configs,
        hours=24.0,
        dt=0.1,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs, episode_length=240),
    )

    assert env.episode_length == 240


def test_large_but_valid_normalised_cost_remains_finite_at_runtime() -> None:
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "generator",
                    "p_max": 1.0e-6,
                    "cost_coeff_linear": 1.0e30,
                    "cost_coeff_quad": 0.0,
                    "device_safe_clipping": False,
                }
            ],
        }
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    _, time_step = env.step(
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.asarray([1.0], dtype=jnp.float32)},
        _episode_step(env.episode_provider, 1),
    )

    assert bool(jnp.isfinite(time_step.costs.raw_agent[0]))
    assert bool(jnp.isfinite(time_step.costs.normalised_agent[0]))
    assert bool(jnp.isfinite(time_step.rewards["home_0"]))


def test_agent_and_device_counts_single_agent():
    env = _single_agent_env()
    assert env.num_agents == 1
    assert env.num_devices == 1
    assert env.agents == ["home_0"]


def test_two_agent_env_counts():
    env = _two_agent_battery_env()
    assert env.num_agents == 2
    assert env.num_devices == 2
    assert set(env.agents) == {"home_0", "home_1"}


@pytest.mark.parametrize("battery_only_catalog", [False, True])
def test_hems_valid_rollout_plot_uses_copper_plate_network(
    tmp_path,
    monkeypatch,
    battery_only_catalog,
):
    """Plot configured devices without requiring telemetry for unused types."""

    class BatteryOnlyHEMS(HEMS):
        device_specs = tuple(
            spec for spec in DEVICE_SPECS if spec.type_name == "battery"
        )

    environment = BatteryOnlyHEMS if battery_only_catalog else HEMS
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(device_name="battery_main")],
        }
    ]
    env = environment(
        agent_configs=configs,
        hours=2,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(
            configs,
            episode_length=2,
            device_specs=environment.device_specs,
        ),
    )

    def zero_action(time_step, state, key):
        del time_step, state
        actions = {
            "home_0": jnp.zeros((1,), dtype=jnp.float32),
        }
        return actions, key

    rollout = collect_rollout(
        env,
        zero_action,
        jax.random.PRNGKey(0),
        episode_index=0,
    )
    output_path = tmp_path / "hems-rollout.png"
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    plot_rollout(env, rollout, save_path=output_path)

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_action_space_matches_device_count_for_multi_device_agent():
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [
                _battery_cfg(),
                _battery_cfg(capacity=6.0, device_name="battery_aux"),
            ],
        },
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    assert env.num_agents == 1
    assert env.num_devices == 2
    assert env.action_space("prosumer").shape == (2,)
    action_space = env.action_space("prosumer")
    actions = action_space.sample(jax.random.PRNGKey(9))
    assert bool(jax.jit(action_space.contains)(actions))
    assert not bool(jax.jit(action_space.contains)(jnp.full((2,), 2.0)))


def test_discrete_action_space_exposes_int32_categorical_indices():
    env = _single_agent_env(
        n_batteries=2,
        action_type="discrete",
        discrete_action_bins=5,
    )

    action_space = env.action_space("home_0")
    action_spec = env.action_spec()["home_0"]
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    _, time_step = _step(
        env,
        jax.random.PRNGKey(1),
        state,
        {"home_0": jnp.asarray([0, 4], dtype=jnp.int32)},
    )

    assert isinstance(action_space, MultiDiscrete)
    np.testing.assert_array_equal(
        action_space.num_categories,
        np.asarray([5, 5], dtype=np.int32),
    )
    assert action_spec.shape == (2,)
    assert action_spec.dtype == np.dtype(np.int32)
    assert time_step.rewards["home_0"].dtype == jnp.float32
    assert bool(jax.jit(action_space.contains)(jnp.array([0, 4], dtype=jnp.int32)))
    assert not bool(jax.jit(action_space.contains)(jnp.array([0, 5], dtype=jnp.int32)))


def test_passive_blocks_do_not_expand_policy_spaces():
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [_battery_cfg(), _demand_cfg(), _solar_cfg()],
        }
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )

    state, time_step = _reset_env(env, jax.random.PRNGKey(0))
    action_components = env.apply_actions(
        jnp.asarray([0.75], dtype=jnp.float32)
    )

    assert env.action_space("prosumer").shape == (1,)
    assert time_step.observations["prosumer"].shape == (OBS_DIM_PER_DEVICE,)
    assert state.profile_values["demand"]["demand"].shape == (1,)
    assert state.profile_values["solar"]["solar"].shape == (1,)
    assert state.profile_values["agent"]["import_price"].shape == (1,)
    np.testing.assert_array_equal(
        np.asarray(action_components),
        np.asarray([0.75], dtype=np.float32),
    )


def test_array_training_preserves_heterogeneous_agent_order_and_gradients():
    from sageflex.agents.batching import (
        build_execution_groups, flatten_group_actions, group_component_indices,
        group_observations,
    )
    from sageflex.algorithms.api import build_environment_metadata

    configs = [
        {"agent_name": "zeta", "devices": [_battery_cfg()]},
        {"agent_name": "alpha", "devices": [
            _battery_cfg(device_name="first"), _battery_cfg(device_name="second"),
        ]},
        {"agent_name": "beta", "devices": [_battery_cfg()]},
    ]
    env = HEMS(
        agent_configs=configs, dt=1.0, environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    metadata = build_environment_metadata(env)
    groups = build_execution_groups(metadata, ("shared", None, "shared"))
    obs_indices = group_component_indices(metadata.observation_specs, groups)
    action_indices = group_component_indices(metadata.action_specs, groups)
    key = jax.random.PRNGKey(4)
    profiles = _episode_step(env.episode_provider, 0)
    with jax.disable_jit():
        state, initial = env.reset_env(key, profiles)
    grouped = group_observations(initial.observations, obs_indices)
    assert tuple(obs.shape for obs in grouped.values()) == ((2, 8), (1, 16))
    assert groups[0].parameter_set_indices == (0, 0)

    actions = {groups[0].key: jnp.asarray([[0.1], [-0.3]], dtype=jnp.float32),
               groups[1].key: jnp.asarray([[0.2, -0.1]], dtype=jnp.float32)}
    commands = flatten_group_actions(actions, action_indices)
    np.testing.assert_array_equal(
        commands, jnp.asarray([0.1, 0.2, -0.1, -0.3], dtype=jnp.float32),
    )
    next_profiles = _episode_step(env.episode_provider, 1)
    offsets = (0, 1, 3, 4)

    def public_step(flat_actions):
        return env.step(key, state, {
            agent: flat_actions[offsets[i]:offsets[i + 1]]
            for i, agent in enumerate(env.agents)
        }, next_profiles)

    public_state, public = public_step(commands)
    next_state, numeric, converged = env.step_arrays(key, state, commands, next_profiles)
    for expected, actual in zip(jax.tree.leaves(public_state), jax.tree.leaves(next_state)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        numeric.observations,
        jnp.concatenate(tuple(public.observations[agent] for agent in env.agents)),
    )
    np.testing.assert_array_equal(
        numeric.rewards, jnp.stack(tuple(public.rewards[agent] for agent in env.agents)),
    )
    assert bool(converged)
    expected_gradient = jax.jacrev(lambda commands: jnp.stack(
        tuple(public_step(commands)[1].rewards[agent] for agent in env.agents)
    ))(commands)
    actual_gradient = jax.jacrev(lambda commands: env.step_arrays(
        key, state, commands, next_profiles,
    )[1].rewards)(commands)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-6, atol=1e-7)
    batched = jax.jit(jax.vmap(lambda command: env.step_arrays(
        key, state, command, next_profiles,
    )[1]))(jnp.stack((commands, commands)))
    np.testing.assert_allclose(
        batched.observations[0], numeric.observations, rtol=1e-6, atol=1e-7,
    )


def test_hems_step_includes_passive_net_load():
    """HEMS sends demand minus solar through the explicit device protocol."""
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [_battery_cfg(), _demand_cfg(), _solar_cfg()],
        }
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(
        profile_values=state.profile_values.copy(
            {
                "demand": state.profile_values["demand"].copy(
                    {"demand": jnp.asarray([2.0], dtype=jnp.float32)}
                ),
                "solar": state.profile_values["solar"].copy(
                    {"solar": jnp.asarray([1.0], dtype=jnp.float32)}
                ),
            }
        )
    )
    actions = {"prosumer": jnp.asarray([0.0], dtype=jnp.float32)}

    next_state, time_step = _step(
        env,
        jax.random.PRNGKey(1),
        state,
        actions,
    )

    assert float(next_state.substation_p_kW) == pytest.approx(1.0)
    np.testing.assert_allclose(
        np.asarray(time_step.costs.raw_agent),
        np.asarray([0.2], dtype=np.float32),
    )


def test_step_accounts_for_x_t_and_returns_the_next_profile_row():
    """Reward uses current signals while returned state contains x_(t+1)."""
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery_cfg(), _demand_cfg(peak_power_kW=1.0)],
        }
    ]
    provider = _provider_for(configs)
    provider._batch["agent"]["import_price"] = (
        provider._batch["agent"]["import_price"]
        .at[0, 0, :2]
        .set(jnp.asarray([0.5, 0.9], dtype=jnp.float32))
    )
    provider._batch["demand"]["demand"] = (
        provider._batch["demand"]["demand"]
        .at[0, 0, :2]
        .set(jnp.asarray([2.0, 9.0], dtype=jnp.float32))
    )
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=provider,
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))

    next_state, time_step = _step(
        env,
        jax.random.PRNGKey(1),
        state,
        {"home": jnp.asarray([0.0], dtype=jnp.float32)},
    )

    np.testing.assert_allclose(time_step.costs.raw_agent, [1.0])
    assert float(next_state.profile_values["demand"]["demand"][0]) == pytest.approx(9.0)
    assert float(
        next_state.profile_values["agent"]["import_price"][0]
    ) == pytest.approx(0.9)


def test_reset_obs_keys_match_agents():
    env = _two_agent_battery_env()
    _, time_step = _reset_env(env, jax.random.PRNGKey(0))
    assert set(time_step.observations) == set(env.agents)


def test_reset_requires_explicit_episode_step():
    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    with pytest.raises(TypeError, match="episode_step"):
        env.reset(jax.random.PRNGKey(0))


def test_reset_obs_shape_single_device_agent():
    env = _two_agent_battery_env()
    _, time_step = _reset_env(env, jax.random.PRNGKey(0))
    for agent in env.agents:
        assert time_step.observations[agent].shape == (OBS_DIM_PER_DEVICE,)


def test_reset_obs_shape_multi_device_agent():
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [_battery_cfg(), _hp_cfg()],
        },
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    _, time_step = _reset_env(env, jax.random.PRNGKey(0))
    assert time_step.observations["prosumer"].shape == (2 * OBS_DIM_PER_DEVICE,)


def test_reset_state_shapes_and_voltage_placeholders():
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    assert state.stored_energy_kWh.shape == (env.num_devices,)
    assert state.indoor_temperature_degC.shape == (env.num_devices,)
    assert int(state.t) == 0
    assert float(state.v_min_A) == pytest.approx(1.0)
    assert float(state.v_max_A) == pytest.approx(1.0)
    assert env.split_episode_count == env.episode_provider.split_episode_count
    state_fields = set(state.__dataclass_fields__)
    assert "episode_batch_idx" not in state_fields
    assert not any(field_name.endswith("_ts") for field_name in state_fields)
    assert "step_count" not in state_fields
    assert "episode_length" not in state_fields
    assert "overflow_penalty_coeff" not in state_fields


def test_protocol_specs_match_real_reset_without_reading_episode_storage():
    env = _two_agent_battery_env()
    state, time_step = _reset_env(env, jax.random.PRNGKey(0))
    expected_state_specs = tree_specs(state)
    expected_time_step_specs = tree_specs(time_step)

    # Spec construction uses static provider layouts and the real eager reset
    # implementation; it never samples or reads an episode payload.
    env.episode_provider._batch = {}
    validate_env(env)

    assert env.observation_spec() == {
        agent: expected_time_step_specs.observations[agent] for agent in env.agents
    }
    assert jax.tree.structure(env.state_spec()) == jax.tree.structure(
        expected_state_specs
    )
    assert jax.tree.leaves(env.state_spec()) == jax.tree.leaves(expected_state_specs)
    assert jax.tree.structure(env.time_step_spec()) == jax.tree.structure(
        expected_time_step_specs
    )
    assert jax.tree.leaves(env.time_step_spec()) == jax.tree.leaves(
        expected_time_step_specs
    )


def test_build_state_updates_custom_derived_fields_on_reset_and_step():
    @struct.dataclass
    class ResearchState(State):
        mean_soc: jax.Array = struct.field(default_factory=lambda: jnp.float32(0))

    class ResearchHEMS(HEMS):
        State = ResearchState

        def build_state(self, **fields):
            state = super().build_state(**fields)
            return state.replace(mean_soc=jnp.mean(state.stored_energy_kWh))

    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = ResearchHEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    np.testing.assert_allclose(state.mean_soc, jnp.mean(state.stored_energy_kWh))
    actions = {"home_0": jnp.ones(env.action_space("home_0").shape, dtype=jnp.float32)}
    next_state, _ = jax.jit(env.step)(
        jax.random.PRNGKey(1),
        state,
        actions,
        _episode_step(env.episode_provider, 1),
    )
    assert not np.allclose(next_state.stored_energy_kWh, state.stored_energy_kWh)
    np.testing.assert_allclose(
        next_state.mean_soc, jnp.mean(next_state.stored_energy_kWh)
    )


def test_step_increments_time():
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}
    next_state, _ = _step(env, jax.random.PRNGKey(0), state, actions)
    assert int(next_state.t) == 1


def test_public_central_state_and_task_constraint_without_network_placeholders():
    class ResearchHEMS(HEMS):
        def build_network(self, **kwargs):
            super().build_network(**kwargs)
            self.global_constraint_names = [*self.global_constraint_names, "effort"]
            self.global_constraint_raw_names = {
                **self.global_constraint_raw_names,
                "effort": "effort_squared",
            }

        def initial_user_state(self, key, state):
            return {"central_signal": jnp.float32(12.0)}

        def update_user_state(
            self, key, previous_state, actions, provisional_next_state
        ):
            return {"central_signal": previous_state.user_state["central_signal"] + 1}

        def get_global_state(self, state, observations):
            return jnp.concatenate(
                (
                    super().get_global_state(state, observations),
                    state.user_state["central_signal"][None],
                )
            )

        def constraints(
            self,
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        ):
            constraints = super().constraints(
                previous_state,
                actions,
                device_output,
                agent_metrics,
                power_flow_output,
                next_state,
            )
            margin = jnp.sum(actions**2) - 0.5
            violation = jax.nn.relu(margin)
            return constraints.replace(
                normalised_global_violations={
                    **constraints.normalised_global_violations,
                    "effort": violation,
                },
                raw_global_violations={
                    **constraints.raw_global_violations,
                    "effort_squared": violation,
                },
                normalised_global_margins={
                    **constraints.normalised_global_margins,
                    "effort": margin,
                },
                raw_global_margins={
                    **constraints.raw_global_margins,
                    "effort_squared": margin,
                },
                global_applicability={
                    **constraints.global_applicability,
                    "effort": jnp.asarray(True),
                },
            )

    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = ResearchHEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    validate_env(env)
    state, initial = _reset_env(env, jax.random.PRNGKey(0))
    assert env.time_step_spec().global_observation.shape == (OBS_DIM_PER_DEVICE + 1,)
    assert float(initial.global_observation[-1]) == 12.0
    actions = {"home_0": jnp.ones((1,), dtype=jnp.float32)}
    _, following = _step(env, jax.random.PRNGKey(1), state, actions)
    assert float(following.global_observation[-1]) == 13.0
    assert float(following.constraints.normalised_global_violations["effort"]) == 0.5
    alternate_state = state.replace(user_state={"central_signal": jnp.float32(77.0)})
    _, alternate = _step(env, jax.random.PRNGKey(1), alternate_state, actions)
    np.testing.assert_array_equal(
        following.observations["home_0"], alternate.observations["home_0"]
    )
    assert float(alternate.global_observation[-1]) == 78.0


def test_rollout_collects_public_transition_outputs_without_jit():
    env = _two_agent_battery_env()

    def constant_actions(_time_step, _state, key):
        actions = {
            agent: jnp.full(
                env.action_space(agent).shape,
                0.25,
                dtype=jnp.float32,
            )
            for agent in env.agents
        }
        return actions, key

    rollout = collect_rollout(
        env,
        constant_actions,
        jax.random.PRNGKey(0),
        num_steps=3,
        jit=False,
    )

    assert rollout.actions["home_0"].shape == (3, 1)
    assert rollout.time_steps.observations["home_0"].shape == (
        3,
        OBS_DIM_PER_DEVICE,
    )
    assert rollout.states.stored_energy_kWh.shape == (3, env.num_devices)
    assert rollout.time_steps.rewards["home_0"].shape == (3,)
    assert rollout.time_steps.truncated.shape == (3,)
    assert rollout.time_steps.costs.raw_agent.shape == (
        3,
        env.num_agents,
    )
    assert rollout.telemetry["device_action_power_kW"].shape == (
        3,
        env.num_devices,
    )
    assert rollout.telemetry["device_action_power_kW"].dtype == np.float32


def test_rollout_jit_and_eager_paths_are_numerically_equivalent():
    env = _two_agent_battery_env()

    def constant_actions(_time_step, _state, key):
        actions = {
            agent: jnp.asarray([0.25], dtype=jnp.float32) for agent in env.agents
        }
        return actions, key

    compiled = collect_rollout(
        env,
        constant_actions,
        jax.random.PRNGKey(7),
        num_steps=3,
    )
    eager = collect_rollout(
        env,
        constant_actions,
        jax.random.PRNGKey(7),
        num_steps=3,
        jit=False,
    )

    assert compiled.num_steps == eager.num_steps

    def assert_float32_equivalent(compiled_values, eager_values):
        np.testing.assert_allclose(
            compiled_values,
            eager_values,
            rtol=1.0e-6,
            atol=1.0e-6,
        )

    jax.tree.map(assert_float32_equivalent, compiled.actions, eager.actions)
    jax.tree.map(assert_float32_equivalent, compiled.states, eager.states)
    jax.tree.map(
        assert_float32_equivalent,
        compiled.time_steps,
        eager.time_steps,
    )
    jax.tree.map(
        assert_float32_equivalent,
        compiled.telemetry,
        eager.telemetry,
    )


@pytest.mark.parametrize("jit", (False, True))
@pytest.mark.parametrize("explicit_state", (False, True))
def test_rollout_uses_the_environments_public_reset(jit, explicit_state):
    class ResetHEMS(HEMS):
        def initial_user_state(self, key, state):
            return {"initial_condition": jax.random.uniform(key, dtype=jnp.float32)}

        def reset(self, key, episode_step):
            return super().reset(jax.random.fold_in(key, 7), episode_step)

        def reset_from_state(self, key, episode_step, init_state_arrays):
            return super().reset_from_state(
                jax.random.fold_in(key, 17),
                episode_step,
                init_state_arrays,
            )

    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = ResetHEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    rollout_key = jax.random.PRNGKey(13)
    step_key, reset_key = jax.random.split(rollout_key)
    episode_step = _episode_step(env.episode_provider, 0)
    state, time_step = env.reset(reset_key, episode_step)
    initial_arrays = None
    if explicit_state:
        initial_arrays = tuple(
            np.asarray(getattr(state, field), dtype=np.float32)
            for field in env.physical_state_fields
        )
        state, time_step = env.reset_from_state(reset_key, episode_step, initial_arrays)

    def constant_actions(_time_step, _state, key):
        return {"home_0": jnp.asarray([0.25], dtype=jnp.float32)}, key

    actions, step_key = constant_actions(time_step, state, step_key)
    _, environment_key = jax.random.split(step_key)
    expected_state, expected_step, expected_telemetry = env.step_with_telemetry(
        environment_key,
        state,
        actions,
        _episode_step(env.episode_provider, 1),
    )
    rollout = collect_rollout(
        env,
        constant_actions,
        rollout_key,
        num_steps=1,
        init_state_arrays=initial_arrays,
        jit=jit,
    )
    for actual_tree, expected_tree in (
        (rollout.states, expected_state),
        (rollout.time_steps, expected_step),
        (rollout.telemetry, expected_telemetry),
    ):
        jax.tree.map(
            lambda actual, expected: np.testing.assert_allclose(
                actual[0],
                expected,
                rtol=1e-6,
                atol=1e-6,
            ),
            actual_tree,
            expected_tree,
        )


def test_rollout_uses_explicit_full_episode_time_indices():
    env = _two_agent_battery_env()
    episode_length = int(env.episode_length)
    time_values = jnp.arange(episode_length, dtype=jnp.float32)[None, None, :]
    env.episode_provider._batch["agent"]["import_price"] = jnp.broadcast_to(
        time_values,
        (1, env.num_agents, episode_length),
    )

    def zero_actions(_time_step, _state, key):
        return {
            agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
            for agent in env.agents
        }, key

    rollout = collect_rollout(
        env,
        zero_actions,
        jax.random.PRNGKey(0),
        num_steps=episode_length,
    )

    import_price = rollout.states.profile_values["agent"]["import_price"][:, 0]
    np.testing.assert_array_equal(import_price[:3], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(
        import_price[-2:],
        [episode_length - 1, episode_length - 1],
    )


def test_step_done_at_episode_end():
    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}

    for _ in range(env.episode_length - 1):
        state, time_step = _step(env, jax.random.PRNGKey(0), state, actions)
    assert not bool(time_step.truncated)

    _, time_step = _step(env, jax.random.PRNGKey(0), state, actions)
    assert bool(time_step.truncated)
    assert not bool(time_step.terminated)
    assert float(time_step.discount) == 0.0


def test_step_infos_use_substation_constraint_namespace():
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(3)) for a in env.agents}
    _, time_step = _step(env, jax.random.PRNGKey(0), state, actions)

    normalised = time_step.constraints.normalised_global_violations
    raw = time_step.constraints.raw_global_violations
    assert "substation" in normalised
    assert np.isfinite(float(normalised["substation"]))
    assert set(raw) == {"substation_kW"}
    assert np.isfinite(float(next(iter(raw.values()))))


@pytest.fixture(scope="module")
def mixed_home_env() -> HEMS:
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                _battery_cfg(capacity=10.0, max_power=5.0),
                _hp_cfg(theta_r=21.0, p_rated=4.0),
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                _battery_cfg(capacity=8.0, max_power=4.0),
                _hp_cfg(theta_r=20.0, p_rated=3.5),
            ],
        },
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    return env


def _idle_actions(env: HEMS) -> dict:
    return {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }


def test_battery_soc_increases_when_charging(mixed_home_env):
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    soc_before = float(state.stored_energy_kWh[0])

    actions = {
        "home_0": jnp.array([1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0, 0.0], dtype=jnp.float32),
    }
    next_state, _ = _step(env, jax.random.PRNGKey(0), state, actions)
    assert float(next_state.stored_energy_kWh[0]) > soc_before


def test_heat_pump_raises_indoor_temp_when_below_setpoint(mixed_home_env):
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(
        indoor_temperature_degC=state.indoor_temperature_degC.at[1].set(15.0)
    )

    actions = {
        "home_0": jnp.array([0.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0, 0.0], dtype=jnp.float32),
    }
    next_state, _ = _step(env, jax.random.PRNGKey(0), state, actions)
    assert float(next_state.indoor_temperature_degC[1]) > 15.0


def test_idle_battery_soc_unchanged(mixed_home_env):
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    soc_before = float(state.stored_energy_kWh[0])

    next_state, _ = _step(env, jax.random.PRNGKey(0), state, _idle_actions(env))
    np.testing.assert_allclose(
        float(next_state.stored_energy_kWh[0]), soc_before, atol=1e-4
    )


def test_substation_violation_is_positive_when_capacity_is_tight():
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(max_power=8.0)],
        },
        {
            "agent_name": "home_1",
            "devices": [_battery_cfg(max_power=8.0)],
        },
    ]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(
            substation_import_limit=0.1, substation_export_limit=0.1
        ),
        episode_provider=_provider_for(configs),
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {
        "home_0": jnp.array([1.0], dtype=jnp.float32),
        "home_1": jnp.array([1.0], dtype=jnp.float32),
    }
    _, time_step = _step(env, jax.random.PRNGKey(0), state, actions)
    assert float(time_step.constraints.raw_global_violations["substation_kW"]) > 0.0
