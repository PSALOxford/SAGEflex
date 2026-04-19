"""Tests for sageflex.jaxmarl_util: spaces, multi_agent_env, and wrappers."""

import numpy as np
import jax
import jax.numpy as jnp
import chex
from functools import partial
from flax import struct

from sageflex.jaxmarl_util.spaces import (
    Box,
    Dict as DictSpace,
    Discrete,
    MultiDiscrete,
    Tuple as TupleSpace,
)
from sageflex.jaxmarl_util.multi_agent_env import MultiAgentEnv, State
from sageflex.jaxmarl_util.wrappers import LogWrapper


# ---------------------------------------------------------------------------
# Spaces
# ---------------------------------------------------------------------------


class TestDiscrete:
    def test_sample_in_range(self):
        space = Discrete(5)
        rng = jax.random.PRNGKey(0)
        for i in range(10):
            rng, key = jax.random.split(rng)
            s = space.sample(key)
            assert int(s) >= 0
            assert int(s) < 5

    def test_contains_valid(self):
        space = Discrete(5)
        assert bool(space.contains(jnp.int32(0)))
        assert bool(space.contains(jnp.int32(4)))

    def test_contains_invalid(self):
        space = Discrete(5)
        assert not bool(space.contains(jnp.int32(-1)))
        assert not bool(space.contains(jnp.int32(5)))

    def test_dtype(self):
        space = Discrete(3)
        rng = jax.random.PRNGKey(42)
        s = space.sample(rng)
        assert s.dtype == jnp.int32

    def test_shape(self):
        space = Discrete(3)
        assert space.shape == ()


class TestMultiDiscrete:
    def test_sample_in_range(self):
        space = MultiDiscrete([3, 4, 2])
        rng = jax.random.PRNGKey(0)
        s = space.sample(rng)
        assert s.shape == (3,)
        assert bool(jnp.all(s >= 0))
        assert bool(s[0] < 3)
        assert bool(s[1] < 4)
        assert bool(s[2] < 2)

    def test_contains_valid(self):
        space = MultiDiscrete([3, 4])
        x = jnp.array([2, 3])
        assert bool(space.contains(x))

    def test_contains_invalid(self):
        space = MultiDiscrete([3, 4])
        x_low = jnp.array([-1, 0])
        x_high = jnp.array([0, 4])
        assert not bool(space.contains(x_low))
        assert not bool(space.contains(x_high))

    def test_shape(self):
        space = MultiDiscrete([2, 5])
        assert space.shape == (2,)


class TestBox:
    def test_sample_in_range(self):
        space = Box(low=-1.0, high=1.0, shape=(4,))
        rng = jax.random.PRNGKey(7)
        s = space.sample(rng)
        assert s.shape == (4,)
        assert bool(jnp.all(s >= -1.0))
        assert bool(jnp.all(s <= 1.0))

    def test_contains_valid(self):
        space = Box(low=0.0, high=1.0, shape=(3,))
        x = jnp.array([0.0, 0.5, 1.0])
        assert bool(space.contains(x))

    def test_contains_invalid_low(self):
        space = Box(low=0.0, high=1.0, shape=(3,))
        x = jnp.array([-0.1, 0.5, 0.5])
        assert not bool(space.contains(x))

    def test_contains_invalid_high(self):
        space = Box(low=0.0, high=1.0, shape=(3,))
        x = jnp.array([0.5, 0.5, 1.1])
        assert not bool(space.contains(x))

    def test_dtype(self):
        space = Box(low=0.0, high=1.0, shape=(2,))
        rng = jax.random.PRNGKey(0)
        s = space.sample(rng)
        assert s.dtype == jnp.float32

    def test_custom_dtype(self):
        space = Box(low=0.0, high=1.0, shape=(2,), dtype=jnp.float64)
        rng = jax.random.PRNGKey(0)
        s = space.sample(rng)
        assert s.dtype == jnp.float64


class TestDictSpace:
    def setup_method(self):
        self.space = DictSpace({"a": Discrete(3), "b": Box(0.0, 1.0, (2,))})

    def test_sample_returns_dict_with_keys(self):
        rng = jax.random.PRNGKey(0)
        s = self.space.sample(rng)
        assert set(s.keys()) == {"a", "b"}

    def test_sample_values_are_valid(self):
        rng = jax.random.PRNGKey(0)
        s = self.space.sample(rng)
        assert bool(self.space.spaces["a"].contains(s["a"]))
        assert bool(self.space.spaces["b"].contains(s["b"]))

    def test_num_spaces(self):
        assert self.space.num_spaces == 2


class TestTupleSpace:
    def setup_method(self):
        self.space = TupleSpace([Discrete(4), Box(0.0, 1.0, (3,))])

    def test_sample_returns_tuple(self):
        rng = jax.random.PRNGKey(1)
        s = self.space.sample(rng)
        assert isinstance(s, tuple)
        assert len(s) == 2

    def test_sample_values_are_valid(self):
        rng = jax.random.PRNGKey(1)
        s = self.space.sample(rng)
        assert bool(self.space.spaces[0].contains(s[0]))
        assert bool(self.space.spaces[1].contains(s[1]))

    def test_num_spaces(self):
        assert self.space.num_spaces == 2


# ---------------------------------------------------------------------------
# MultiAgentEnv — minimal concrete implementation for testing
# ---------------------------------------------------------------------------


@struct.dataclass
class _SimpleState:
    done: chex.Array
    step: int
    obs: chex.Array


class _SimpleEnv(MultiAgentEnv):
    """Two-agent env where each agent observes a 2-d vector and takes a discrete action."""

    agents = ["agent_0", "agent_1"]
    num_devices = 2
    device_agents = ["agent_0", "agent_1"]
    obs_dim = 2
    max_steps = 3

    def __init__(self):
        super().__init__(num_agents=2)
        self.observation_spaces = {
            "agent_0": Box(-1.0, 1.0, (self.obs_dim,)),
            "agent_1": Box(-1.0, 1.0, (self.obs_dim,)),
        }
        self.action_spaces = {
            "agent_0": Discrete(3),
            "agent_1": Discrete(3),
        }

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey):
        obs_val = jnp.zeros((self.obs_dim,))
        state = _SimpleState(
            done=jnp.bool_(False),
            step=0,
            obs=obs_val,
        )
        obs = {"agent_0": obs_val, "agent_1": obs_val}
        return obs, state

    def get_obs(self, state: _SimpleState):
        return {"agent_0": state.obs, "agent_1": state.obs}

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: chex.PRNGKey, state: _SimpleState, actions):
        new_step = state.step + 1
        done_flag = jnp.bool_(new_step >= self.max_steps)
        new_state = _SimpleState(done=done_flag, step=new_step, obs=state.obs)
        obs = self.get_obs(new_state)
        rewards = {"agent_0": jnp.float32(1.0), "agent_1": jnp.float32(1.0)}
        dones = {"agent_0": done_flag, "agent_1": done_flag, "__all__": done_flag}
        return obs, new_state, rewards, dones, {}


class TestMultiAgentEnv:
    def setup_method(self):
        self.env = _SimpleEnv()

    def test_name(self):
        assert self.env.name == "_SimpleEnv"

    def test_observation_space(self):
        sp = self.env.observation_space("agent_0")
        assert isinstance(sp, Box)

    def test_action_space(self):
        sp = self.env.action_space("agent_1")
        assert isinstance(sp, Discrete)

    def test_reset_returns_obs_and_state(self):
        key = jax.random.PRNGKey(0)
        obs, state = self.env.reset(key)
        assert set(obs.keys()) == {"agent_0", "agent_1"}
        assert obs["agent_0"].shape == (self.env.obs_dim,)

    def test_step_env_increments_step(self):
        key = jax.random.PRNGKey(0)
        obs, state = self.env.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(1)}
        obs2, state2, rewards, dones, info = self.env.step_env(key, state, actions)
        assert int(state2.step) == 1

    def test_step_auto_resets_on_done(self):
        """After max_steps, __all__ done is True and env auto-resets."""
        key = jax.random.PRNGKey(0)
        _, state = self.env.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        for _ in range(self.env.max_steps):
            key, subkey = jax.random.split(key)
            obs, state, rewards, dones, info = self.env.step(subkey, state, actions)
        # After the final step that triggers done, auto-reset gives step=0
        assert int(state.step) == 0

    def test_rewards_shape(self):
        key = jax.random.PRNGKey(1)
        _, state = self.env.reset(key)
        actions = {"agent_0": jnp.int32(2), "agent_1": jnp.int32(0)}
        _, _, rewards, _, _ = self.env.step_env(key, state, actions)
        assert set(rewards.keys()) == {"agent_0", "agent_1"}

    def test_dones_contains_all_key(self):
        key = jax.random.PRNGKey(1)
        _, state = self.env.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        _, _, _, dones, _ = self.env.step_env(key, state, actions)
        assert "__all__" in dones


# ---------------------------------------------------------------------------
# LogWrapper
# ---------------------------------------------------------------------------


class TestLogWrapper:
    def setup_method(self):
        self.env = _SimpleEnv()
        self.wrapper = LogWrapper(self.env)

    def test_reset_state_has_zero_returns(self):
        key = jax.random.PRNGKey(0)
        obs, log_state = self.wrapper.reset(key)
        np.testing.assert_array_equal(
            np.asarray(log_state.episode_returns), np.zeros(2)
        )
        np.testing.assert_array_equal(
            np.asarray(log_state.episode_lengths), np.zeros(2)
        )

    def test_step_increments_episode_length(self):
        key = jax.random.PRNGKey(0)
        obs, log_state = self.wrapper.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        key, subkey = jax.random.split(key)
        _, log_state2, _, _, _ = self.wrapper.step(subkey, log_state, actions)
        # episode_lengths increases by 1 per step (unless done)
        np.testing.assert_array_equal(
            np.asarray(log_state2.episode_lengths), np.ones(2)
        )

    def test_step_accumulates_returns(self):
        key = jax.random.PRNGKey(0)
        _, log_state = self.wrapper.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        key, subkey = jax.random.split(key)
        _, log_state2, _, _, _ = self.wrapper.step(subkey, log_state, actions)
        # Each agent gets reward 1.0 per step; episode_returns should be [1., 1.]
        np.testing.assert_allclose(
            np.asarray(log_state2.episode_returns), np.ones(2), rtol=1e-6
        )

    def test_step_info_has_returned_episode_keys(self):
        key = jax.random.PRNGKey(0)
        _, log_state = self.wrapper.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        key, subkey = jax.random.split(key)
        _, _, _, _, info = self.wrapper.step(subkey, log_state, actions)
        assert "returned_episode_returns" in info
        assert "returned_episode_lengths" in info
        assert "returned_episode" in info

    def test_replace_info_clears_info(self):
        wrapper = LogWrapper(self.env, replace_info=True)
        key = jax.random.PRNGKey(0)
        _, log_state = wrapper.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        key, subkey = jax.random.split(key)
        _, _, _, _, info = wrapper.step(subkey, log_state, actions)
        # With replace_info=True, the original env info dict is cleared but
        # LogWrapper still appends its own keys
        assert "returned_episode_returns" in info

    def test_getattr_delegates_to_env(self):
        assert self.wrapper.num_agents == self.env.num_agents

    def test_episode_return_on_done(self):
        """After a complete episode, returned_episode_returns should be non-zero."""
        key = jax.random.PRNGKey(42)
        _, log_state = self.wrapper.reset(key)
        actions = {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        for _ in range(self.env.max_steps):
            key, subkey = jax.random.split(key)
            _, log_state, _, dones, info = self.wrapper.step(subkey, log_state, actions)
        # After the episode ends, returned_episode_returns should be max_steps * reward
        np.testing.assert_allclose(
            np.asarray(info["returned_episode_returns"]),
            np.full(2, self.env.max_steps, dtype=np.float32),
            rtol=1e-6,
        )
