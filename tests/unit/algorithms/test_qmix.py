"""Focused checks for QMIX's two defining mathematical boundaries."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.qmix import (
    QMixer,
    _decode_joint_action,
    _encode_joint_action,
)


def test_factored_action_round_trips_without_padding() -> None:
    cardinalities = (3, 5, 2)
    actions = jnp.asarray([[0, 0, 0], [2, 4, 1], [1, 3, 0]], dtype=jnp.int32)

    encoded = _encode_joint_action(actions, cardinalities)
    decoded = _decode_joint_action(encoded, cardinalities)

    np.testing.assert_array_equal(decoded, actions)
    np.testing.assert_array_equal(encoded, jnp.asarray([0, 29, 16]))


def test_mixer_is_monotonic_in_each_agent_q_value() -> None:
    mixer = QMixer(num_agents=3, embedding_dim=8, hypernet_hidden_dim=16)
    agent_q = jnp.asarray([0.2, -0.4, 1.1], dtype=jnp.float32)
    state = jnp.linspace(-1.0, 1.0, 7, dtype=jnp.float32)
    params = mixer.init(jax.random.PRNGKey(7), agent_q, state)

    gradient = jax.grad(lambda values: mixer.apply(params, values, state))(agent_q)

    assert bool(jnp.all(gradient >= 0.0))
