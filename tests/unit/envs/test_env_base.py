"""
Tests for SAGEflexBase via the HEMS environment.

Covers device initialisation, initial state array derivation,
mixed agent configs, and the reset/step interface.
"""

import jax
import numpy as np

from sageflex.envs.hems import HEMS, EnvParams


def battery_cfg(capacity=10.0, end_soc_target=5.0, max_power=5.0):
    return {
        "type": "battery",
        "capacity": capacity,
        "end_soc_target": end_soc_target,
        "max_power": max_power,
        "action_type": "continuous",
        "action_dim": 1,
    }


def heat_pump_cfg(theta_r=21.0, p_rated=4.0):
    return {
        "type": "heat_pump",
        "theta_r": theta_r,
        "p_rated": p_rated,
        "action_type": "continuous",
        "action_dim": 1,
    }


# ---------------------------------------------------------------------------
# Device initialisation
# ---------------------------------------------------------------------------


def test_hems_default_init_creates_correct_agent_count():
    """HEMS with default configs should have the right number of devices and action spaces."""
    env = HEMS(num_devices=3, dt=1.0, data_size=5)

    assert env.num_devices == 3
    assert len(env.device_agents) == 3
    assert set(env.device_agents) == {"device_0", "device_1", "device_2"}
    assert len(env.device_action_spaces) == 3


def test_hems_init_soc_matches_battery_end_soc_target():
    """init_soc for each battery agent should equal that battery's end_soc_target."""
    configs = [
        battery_cfg(capacity=10.0, end_soc_target=4.0),
        battery_cfg(capacity=8.0, end_soc_target=6.0),
    ]
    env = HEMS(agent_configs=configs, dt=1.0, data_size=5)

    np.testing.assert_allclose(float(env.init_soc[0]), 4.0, atol=1e-4)
    np.testing.assert_allclose(float(env.init_soc[1]), 6.0, atol=1e-4)


def test_hems_mixed_agents_init_state_arrays():
    """
    With a mixed battery + heat_pump setup:
    - init_soc should be nonzero only at battery indices
    - init_indoor_temp should be nonzero (setpoint) only at heat pump indices
    """
    configs = [
        battery_cfg(capacity=10.0, end_soc_target=5.0),
        heat_pump_cfg(theta_r=22.0),
    ]
    env = HEMS(agent_configs=configs, dt=1.0, data_size=5)

    # Battery at index 0
    np.testing.assert_allclose(float(env.init_soc[0]), 5.0, atol=1e-4)
    np.testing.assert_allclose(float(env.init_soc[1]), 0.0, atol=1e-4)

    # Heat pump at index 1
    np.testing.assert_allclose(float(env.init_indoor_temp[1]), 22.0, atol=1e-4)
    np.testing.assert_allclose(float(env.init_indoor_temp[0]), 0.0, atol=1e-4)


def test_hems_batched_devices_stacked_correctly():
    """
    batched_batteries should be a single BlockBattery whose array fields have
    length equal to the number of battery agents.
    """
    configs = [
        battery_cfg(capacity=10.0),
        battery_cfg(capacity=6.0),
        battery_cfg(capacity=8.0),
    ]
    env = HEMS(agent_configs=configs, dt=1.0, data_size=5)

    assert env.batched_batteries is not None
    assert env.batched_heat_pumps is None
    assert env.batched_batteries.battery_capacity.shape == (3,)
    np.testing.assert_allclose(
        np.asarray(env.batched_batteries.battery_capacity),
        [10.0, 6.0, 8.0],
        atol=1e-4,
    )


def test_hems_capacity_scaler_applied_to_init_soc():
    """capacity_scaler in EnvParams should scale end_soc_target in init_soc."""
    scaler = 2.0
    configs = [battery_cfg(capacity=10.0, end_soc_target=5.0)]
    env = HEMS(
        agent_configs=configs,
        dt=1.0,
        data_size=5,
        env_params=EnvParams(capacity_scaler=scaler),
    )

    # end_soc_target is scaled by capacity_scaler in init_devices
    np.testing.assert_allclose(float(env.init_soc[0]), 5.0 * scaler, atol=1e-4)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


def test_hems_reset_returns_correct_shapes():
    """reset() should return observations and a state with shapes matching num_devices."""
    env = HEMS(num_devices=2, dt=1.0, data_size=5)
    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key, data_idx=0)

    assert set(obs.keys()) == set(env.device_agents)
    for agent in env.device_agents:
        assert obs[agent].shape == (5,), f"obs shape mismatch for {agent}"

    assert state.soc.shape == (2,)
    assert state.indoor_temp.shape == (2,)
    assert int(state.t) == 0


def test_hems_reset_soc_initialised_from_init_soc():
    """State SoC after reset should equal env.init_soc."""
    configs = [
        battery_cfg(capacity=10.0, end_soc_target=3.5),
        battery_cfg(capacity=8.0, end_soc_target=4.0),
    ]
    env = HEMS(agent_configs=configs, dt=1.0, data_size=5)
    key = jax.random.PRNGKey(42)
    _, state = env.reset(key, data_idx=0)

    np.testing.assert_allclose(
        np.asarray(state.soc), np.asarray(env.init_soc), atol=1e-4
    )


def test_hems_reset_different_data_idx_gives_different_prices():
    """Resetting with different data_idx values should produce different price observations."""
    env = HEMS(num_devices=1, dt=1.0, data_size=10)

    # Import prices at t=0 for the two data indices should differ
    prices_0 = np.asarray(env.import_price[0, :, 0])
    prices_4 = np.asarray(env.import_price[4, :, 0])
    assert not np.allclose(prices_0, prices_4), (
        "Expected different prices for different data indices"
    )


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def test_hems_step_advances_time():
    """step_env should increment state.t by 1."""
    env = HEMS(num_devices=2, dt=1.0, data_size=5)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, data_idx=0)

    actions = {agent: env.action_space(agent).sample(key) for agent in env.device_agents}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert int(next_state.t) == 1


def test_hems_step_done_at_episode_end():
    """Done flag should be True only when t reaches episode_length."""
    env = HEMS(num_devices=2, dt=1.0, data_size=5, hours=4)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, data_idx=0)
    actions = {agent: env.action_space(agent).sample(key) for agent in env.device_agents}

    dones: dict[str, bool] = {agent: False for agent in env.device_agents}
    dones["__all__"] = False
    # Step through all but last step — should not be done
    for _ in range(env.episode_length - 1):
        _, state, _, dones, _ = env.step_env(key, state, actions)
    assert not bool(dones["__all__"])

    # One more step — should be done
    _, state, _, dones, _ = env.step_env(key, state, actions)
    assert bool(dones["__all__"])


def test_hems_rewards_are_finite():
    """All rewards returned by step_env should be finite scalars."""
    env = HEMS(num_devices=3, dt=1.0, data_size=5)
    key = jax.random.PRNGKey(7)
    _, state = env.reset(key, data_idx=0)
    actions = {agent: env.action_space(agent).sample(key) for agent in env.device_agents}

    _, _, rewards, _, _ = env.step_env(key, state, actions)

    for agent, r in rewards.items():
        assert np.isfinite(float(r)), f"non-finite reward for {agent}"
