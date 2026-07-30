import numpy as np

import jax
import jax.numpy as jnp

import pytest

from sageflex.algorithms.util import batchify, linear_schedule, unbatchify, gae
from sageflex.types import Transition


def test_batchify_equal_dims():
    agent_list = ["a", "b", "c"]
    num_envs = 2
    num_agents = len(agent_list)
    num_actors = num_envs * num_agents

    # create per-agent arrays with same last dim
    # shape per agent: (num_envs, feat)
    feat = 3
    x: dict[str, jax.Array] = {
        "a": jnp.arange(num_envs * feat).reshape((num_envs, feat)),
        "b": jnp.arange(num_envs * feat, num_envs * feat * 2).reshape((num_envs, feat)),
        "c": jnp.arange(num_envs * feat * 2, num_envs * feat * 3).reshape(
            (num_envs, feat)
        ),
    }

    out = batchify(x, agent_list, num_actors)
    # shape should be (num_actors, feat)
    assert out.shape[0] == num_actors
    assert out.shape[1] == feat

    # ordering check: rows 0..num_envs-1 correspond to agent 'a' envs,
    # rows num_envs..2*num_envs-1 are 'b', etc.
    # Compare first env of each agent
    np.testing.assert_array_equal(np.asarray(out[0]), x["a"][0])
    np.testing.assert_array_equal(np.asarray(out[num_envs]), x["b"][0])
    np.testing.assert_array_equal(np.asarray(out[2 * num_envs]), x["c"][0])


def test_batchify_padding():
    agent_list = ["a", "b"]
    num_envs = 3
    num_agents = len(agent_list)
    num_actors = num_envs * num_agents

    # agent 'a' has last dim 2, 'b' has last dim 4 -> padding needed for 'a'
    x = {
        "a": jnp.arange(num_envs * 2).reshape((num_envs, 2)),
        "b": jnp.arange(num_envs * 4).reshape((num_envs, 4)),
    }

    out = batchify(x, agent_list, num_actors)
    # max dim is 4, so out shape should be (num_actors, 4)
    assert out.shape == (num_actors, 4)

    # check that 'a' rows were zero-padded on the right
    a_row0 = np.asarray(out[0]).ravel()
    expected_a0 = np.concatenate([x["a"][0], np.zeros(2)], axis=0)
    np.testing.assert_array_equal(a_row0, expected_a0)


def test_unbatchify_roundtrip():
    agent_list = ["a", "b"]
    num_envs = 2
    num_agents = len(agent_list)
    num_actors = num_envs * num_agents

    feat = 5
    # create a flattened actor array of shape (num_actors, feat)
    arr = jnp.arange(num_actors * feat).reshape((num_actors, feat))
    out = unbatchify(arr, agent_list, num_envs, num_agents)

    assert set(out.keys()) == set(agent_list)
    assert out["a"].shape == (num_envs, feat)

    # verify that re-batching (concatenating per-agent arrays back in agent order) yields original array
    rebatched = np.concatenate(
        [np.asarray(out[a]) for a in agent_list], axis=0
    ).reshape((num_actors, feat))
    np.testing.assert_array_equal(rebatched, arr)


def test_roundtrip_batchify_unbatchify_with_padding():
    """Stacking agents with padding and then unbatchifying should preserve per-agent-per-env values (within padding)."""
    agent_list = ["x", "y"]
    num_envs = 2
    feat_x = 2
    feat_y = 4
    num_actors = num_envs * len(agent_list)

    x = {
        "x": jnp.arange(num_envs * feat_x).reshape((num_envs, feat_x)),
        "y": jnp.arange(num_envs * feat_y).reshape((num_envs, feat_y)),
    }

    bat = batchify(x, agent_list, num_actors)
    out = unbatchify(bat, agent_list, num_envs, num_agents=2)

    # out['x'] will have been padded to feat_y; check the original part matches
    np.testing.assert_array_equal(np.asarray(out["x"])[:, :feat_x], x["x"])
    np.testing.assert_array_equal(np.asarray(out["y"]), x["y"])


def test_gae():
    gamma = 0.9
    lam = 0.95

    T = 3  # number of timesteps

    done = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    value = jnp.array([0.5, 0.5, 0.5], dtype=jnp.float32)
    reward = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)

    # Placeholder arrays for the other fields; shapes must be time-major.
    action = jnp.zeros((T, 1), dtype=jnp.float32)
    log_prob = jnp.zeros((T,), dtype=jnp.float32)
    # obs: (T, obs_dim=3)
    obs = jnp.zeros((T, 3), dtype=jnp.float32)
    info = jnp.zeros((T,), dtype=jnp.float32)

    traj = Transition(
        done=done,
        action=action,
        value=value,
        reward=reward,
        log_prob=log_prob,
        obs=obs,
        info=info,
    )

    last_val = jnp.array(0.0, dtype=jnp.float32)

    advantages, targets = gae(
        traj,
        last_val,
        gamma=jnp.asarray(gamma, jnp.float32),
        lam=jnp.asarray(lam, jnp.float32),
    )

    # t=2 (done=1):
    #   delta2 = r2 + gamma*nextV*(1-done2) - V2 = 1 + 0 - 0.5 = 0.5
    #   gae2   = delta2 + gamma*lam*(1-done2)*gae_next = 0.5 + 0 = 0.5
    #
    # t=1 (done=0), nextV = V2 = 0.5:
    #   delta1 = 1 + 0.9*0.5 - 0.5 = 0.95
    #   gae1   = 0.95 + 0.9*0.95*gae2 = 0.95 + 0.855*0.5 = 1.3775
    #
    # t=0 (done=0), nextV = V1 = 0.5:
    #   delta0 = 1 + 0.9*0.5 - 0.5 = 0.95
    #   gae0   = 0.95 + 0.9*0.95*gae1 = 0.95 + 0.855*1.3775 = 2.1272625
    expected_adv = np.array([2.1277625, 1.3775, 0.5], dtype=np.float32)
    expected_tgt = expected_adv + np.array([0.5, 0.5, 0.5], dtype=np.float32)

    assert advantages.shape == (T,)
    assert targets.shape == (T,)

    np.testing.assert_allclose(
        np.asarray(advantages), expected_adv, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(np.asarray(targets), expected_tgt, rtol=1e-6, atol=1e-6)


# ==============================================================================
# linear_schedule
# ==============================================================================

def test_linear_schedule_at_start_returns_full_lr():
    cfg = {"LR": 1e-3, "NUM_MINIBATCHES": 4, "UPDATE_EPOCHS": 10, "NUM_UPDATES": 100}
    schedule = linear_schedule(cfg)
    # count=0 → frac = 1 - 0//40 / 100 = 1.0
    assert float(schedule(0)) == pytest.approx(1e-3)


def test_linear_schedule_decays_linearly():
    cfg = {"LR": 1.0, "NUM_MINIBATCHES": 1, "UPDATE_EPOCHS": 1, "NUM_UPDATES": 10}
    schedule = linear_schedule(cfg)
    # count=5 → frac = 1 - 5//1 / 10 = 1 - 0.5 = 0.5
    assert float(schedule(5)) == pytest.approx(0.5)


def test_linear_schedule_reaches_zero_at_end():
    cfg = {"LR": 1.0, "NUM_MINIBATCHES": 1, "UPDATE_EPOCHS": 1, "NUM_UPDATES": 10}
    schedule = linear_schedule(cfg)
    # count=10 → frac = 1 - 10//1 / 10 = 0.0
    assert float(schedule(10)) == pytest.approx(0.0)
