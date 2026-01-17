import numpy as np

import jax
import jax.numpy as jnp

from sageflex.algorithms.util import batchify, unbatchify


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
