"""
Tests for the grouped-agent HEMS environment.

Covers grouped agent/device initialisation, reset/step interface, observation
shapes, info structure, and simple device physics checks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs.hems import HEMS, EnvParams
from ._info_schema import assert_standard_info_schema


OBS_DIM_PER_DEVICE = 8


class _ArrayEpisodeProvider(BaseEpisodeProvider):
    """Compact in-memory provider used by HEMS unit tests."""

    def __init__(
        self,
        *,
        num_devices: int,
        episode_length: int,
        device_types: tuple[str, ...] | None = None,
        split_episode_count: int = 3,
    ) -> None:
        super().__init__()
        self.num_devices = num_devices
        self.episode_length = episode_length
        self.episodes_per_batch = 1
        self.split_episode_count = split_episode_count

        configured_types = device_types or ("battery",) * num_devices
        if len(configured_types) != num_devices:
            raise ValueError("device_types must contain one entry per device.")

        self.device_layouts = {}
        self._batch = {}
        for device_type in ("battery", "heat_pump", "gen"):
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
            type_batch = {
                "import_price": jnp.full(shape, 0.2, dtype=jnp.float32),
                "export_price": jnp.full(shape, 0.1, dtype=jnp.float32),
                "demand": jnp.full(shape, 1.0, dtype=jnp.float32),
                "solar": jnp.zeros(shape, dtype=jnp.float32),
            }
            if device_type == "heat_pump":
                type_batch["outdoor_temp"] = jnp.full(
                    shape, 15.0, dtype=jnp.float32
                )

            self._batch[device_type] = type_batch
            self.device_layouts[device_type] = {
                "device_indices": device_indices,
                "source_indices": np.arange(num_sources, dtype=np.int32),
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

    def get_normalization_stats(self, split: str | None = None):
        del split
        zeros = jnp.zeros((self.num_devices,), dtype=jnp.float32)
        ones = jnp.ones((self.num_devices,), dtype=jnp.float32)
        return {
            "import_price_min": zeros,
            "import_price_max": ones,
            "export_price_min": zeros,
            "export_price_max": ones,
            "net_demand_min": zeros,
            "net_demand_max": ones,
            "outdoor_temp_min": zeros,
            "outdoor_temp_max": ones,
        }


def _provider(
    num_devices: int,
    episode_length: int = 24,
    device_types: tuple[str, ...] | None = None,
    split_episode_count: int = 3,
) -> BaseEpisodeProvider:
    return _ArrayEpisodeProvider(
        num_devices=num_devices,
        episode_length=episode_length,
        device_types=device_types,
        split_episode_count=split_episode_count,
    )


def _params(
    capacity_scaler: float = 1.0,
    overflow_penalty_coeff: float = 1.0,
    substation_cap: float = 10.0,
    substation_cap_reverse: float = 8.0,
) -> EnvParams:
    return EnvParams(
        capacity_scaler=capacity_scaler,
        overflow_penalty_coeff=overflow_penalty_coeff,
        substation_cap=substation_cap,
        substation_cap_reverse=substation_cap_reverse,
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


def _step_env(
    env: HEMS,
    key: jax.Array,
    state,
    actions: dict[str, jax.Array],
):
    # The terminal transition repeats the last valid data step explicitly.
    next_time_index = min(int(state.t) + 1, env.episode_length - 1)
    return env.step_env(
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


def _single_agent_env(n_batteries: int = 1, **kwargs) -> HEMS:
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
        env_params=_params(),
        episode_provider=_provider(num_devices=n_batteries),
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
        env_params=_params(),
        episode_provider=_provider(num_devices=2),
    )
    return env


def test_missing_agent_configs_raises():
    with pytest.raises(ValueError, match="agent_configs"):
        HEMS(
            agent_configs=None,
            dt=1.0,
            env_params=_params(),
            episode_provider=_provider(num_devices=1),
        )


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
        env_params=_params(),
        episode_provider=_provider(num_devices=2),
    )
    assert env.num_agents == 1
    assert env.num_devices == 2
    assert env.action_space("prosumer").shape == (2,)


def test_reset_obs_keys_match_agents():
    env = _two_agent_battery_env()
    obs, _ = _reset_env(env, jax.random.PRNGKey(0))
    assert set(obs.keys()) == set(env.agents)


def test_reset_requires_explicit_episode_step():
    env = HEMS(
        agent_configs=[{"agent_name": "home_0", "devices": [_battery_cfg()]}],
        dt=1.0,
        env_params=_params(),
        episode_provider=_provider(num_devices=1),
    )
    with pytest.raises(TypeError, match="episode_step"):
        env.reset(jax.random.PRNGKey(0))


def test_reset_obs_shape_single_device_agent():
    env = _two_agent_battery_env()
    obs, _ = _reset_env(env, jax.random.PRNGKey(0))
    for agent in env.agents:
        assert obs[agent].shape == (OBS_DIM_PER_DEVICE,)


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
        env_params=_params(),
        episode_provider=_provider(
            num_devices=2,
            device_types=("battery", "heat_pump"),
        ),
    )
    obs, _ = _reset_env(env, jax.random.PRNGKey(0))
    assert obs["prosumer"].shape == (2 * OBS_DIM_PER_DEVICE,)


def test_reset_state_shapes_and_voltage_placeholders():
    env = _two_agent_battery_env()
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    assert state.soc.shape == (env.num_devices,)
    assert state.indoor_temp.shape == (env.num_devices,)
    assert int(state.t) == 0
    assert float(state.v_min_A) == pytest.approx(1.0)
    assert float(state.v_max_A) == pytest.approx(1.0)
    assert env.split_episode_count == env.episode_provider.split_episode_count
    state_fields = set(state.__dataclass_fields__)
    assert "episode_batch_idx" not in state_fields
    assert not any(field_name.endswith("_ts") for field_name in state_fields)


def test_step_increments_time():
    env = _two_agent_battery_env()
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}
    _, next_state, _, _, _ = _step_env(
        env, jax.random.PRNGKey(0), state, actions
    )
    assert int(next_state.t) == 1


def test_step_done_at_episode_end():
    env = HEMS(
        agent_configs=[{"agent_name": "home_0", "devices": [_battery_cfg()]}],
        dt=1.0,
        env_params=_params(),
        episode_provider=_provider(num_devices=1),
    )
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}

    for _ in range(env.episode_length - 1):
        _, state, _, dones, _ = _step_env(
            env, jax.random.PRNGKey(0), state, actions
        )
    assert not bool(dones["__all__"])

    _, _, _, dones, _ = _step_env(env, jax.random.PRNGKey(0), state, actions)
    assert bool(dones["__all__"])


def test_step_infos_use_substation_constraint_namespace():
    env = _two_agent_battery_env()
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(3)) for a in env.agents}
    _, _, _, _, infos = _step_env(env, jax.random.PRNGKey(0), state, actions)

    assert_standard_info_schema(env, infos)
    assert "substation" in infos["normalised"]["global_constraints"]
    assert np.isfinite(float(infos["normalised"]["global_constraints"]["substation"]))
    assert len(infos["original"]["global_constraints"]) == 1
    assert np.isfinite(float(next(iter(infos["original"]["global_constraints"].values()))))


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
        env_params=_params(),
        episode_provider=_provider(
            num_devices=4,
            device_types=("battery", "heat_pump", "battery", "heat_pump"),
        ),
    )
    return env


def _idle_actions(env: HEMS) -> dict:
    return {
        agent: jnp.zeros(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }


def test_battery_soc_increases_when_charging(mixed_home_env):
    env = mixed_home_env
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    soc_before = float(state.soc[0])

    actions = {
        "home_0": jnp.array([1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0, 0.0], dtype=jnp.float32),
    }
    _, next_state, _, _, _ = _step_env(
        env, jax.random.PRNGKey(0), state, actions
    )
    assert float(next_state.soc[0]) > soc_before


def test_heat_pump_raises_indoor_temp_when_below_setpoint(mixed_home_env):
    env = mixed_home_env
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(indoor_temp=state.indoor_temp.at[1].set(15.0))

    actions = {
        "home_0": jnp.array([0.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0, 0.0], dtype=jnp.float32),
    }
    _, next_state, _, _, _ = _step_env(
        env, jax.random.PRNGKey(0), state, actions
    )
    assert float(next_state.indoor_temp[1]) > 15.0


def test_idle_battery_soc_unchanged(mixed_home_env):
    env = mixed_home_env
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    soc_before = float(state.soc[0])

    _, next_state, _, _, _ = _step_env(
        env, jax.random.PRNGKey(0), state, _idle_actions(env)
    )
    np.testing.assert_allclose(float(next_state.soc[0]), soc_before, atol=1e-4)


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
        env_params=_params(substation_cap=0.1, substation_cap_reverse=0.1),
        episode_provider=_provider(num_devices=2),
    )
    _, state = _reset_env(env, jax.random.PRNGKey(0))
    actions = {
        "home_0": jnp.array([1.0], dtype=jnp.float32),
        "home_1": jnp.array([1.0], dtype=jnp.float32),
    }
    _, _, _, _, infos = _step_env(env, jax.random.PRNGKey(0), state, actions)
    assert float(next(iter(infos["original"]["global_constraints"].values()))) > 0.0
