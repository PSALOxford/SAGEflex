"""Focused checks for QMIX action encoding, mixing, and replay targets."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.qmix import (
    QMIX,
    QMixer,
    TrainingConfig,
    _decode_joint_action,
    _encode_joint_action,
)
from sageflex.envs import HEMS
from envs.test_distnet_env import _provider_for


def test_factored_action_round_trips_without_padding() -> None:
    cardinalities = (3, 5, 2)
    actions = jnp.asarray([[0, 0, 0], [2, 4, 1], [1, 3, 0]], dtype=jnp.int32)

    encoded = _encode_joint_action(actions, cardinalities)
    decoded = _decode_joint_action(encoded, cardinalities)

    np.testing.assert_array_equal(decoded, actions)
    np.testing.assert_array_equal(encoded, jnp.asarray([0, 29, 16]))


@pytest.mark.parametrize("width", (8, np.int8(64)))
def test_mixer_is_monotonic_in_each_agent_q_value(width) -> None:
    mixer = QMixer(num_agents=3, embedding_dim=width, hypernet_hidden_dim=16)
    agent_q = jnp.asarray([0.2, -0.4, 1.1], dtype=jnp.float32)
    state = jnp.linspace(-1.0, 1.0, 7, dtype=jnp.float32)
    params = mixer.init(jax.random.PRNGKey(7), agent_q, state)

    gradient = jax.grad(lambda values: mixer.apply(params, values, state))(agent_q)

    assert bool(jnp.all(gradient >= 0.0))


@pytest.mark.parametrize("rollout_steps", (3, 4), ids=("nonterminal-cut", "terminal"))
def test_qmix_replay_respects_the_last_available_transition(rollout_steps) -> None:
    """A collection boundary must not invent a terminal environment transition."""
    agents = [{
        "agent_name": "home",
        "devices": [{"type": "battery", "device_name": "battery"}],
    }]
    provider = _provider_for(
        agents, episode_length=4, num_parallel_envs=2, network_requirements=(),
    )
    env = HEMS(
        agent_configs=agents, hours=2, dt=0.5, action_type="discrete",
        episode_provider=provider,
    )
    config = TrainingConfig(
        algorithm=QMIX, environment=HEMS, action_type="discrete",
        agent_configs=agents, num_parallel_envs=2, hours=2, dt=0.5,
        steps_per_environment_per_update=rollout_steps, training_updates=1,
        hidden_dims=(4, 4), mixer_embedding_dim=4, mixer_hypernet_hidden_dim=4,
        replay_capacity=128, replay_batch_size=4, learning_starts=100,
        gradient_steps_per_update=1, gamma=0.9,
        epsilon_start=0.1, epsilon_end=0.9, epsilon_anneal_updates=np.int64(4),
    )
    episode_batch = next(provider)
    replay_snapshots = []
    for n_step in (1, 3):
        learner = QMIX.build_learner(replace(config, n_step=n_step), env)
        initial_state = learner.initialize(jax.random.key(7))
        updated_state, metrics = learner.update(initial_state, episode_batch)
        assert np.all(np.isfinite(metrics.metric_values))
        epsilon = learner.metric_names.index("epsilon")
        assert metrics.metric_values[epsilon] == pytest.approx(0.1)
        if n_step == 1:
            _, halfway = learner.update(initial_state.replace(update_count=jnp.int32(2)), episode_batch)
            assert halfway.metric_values[epsilon] == pytest.approx(0.5)
        replay_snapshots.append(updated_state.replay)
    one_step, three_step = replay_snapshots

    # Replay is environment-major. Compute each target using actual one-step
    # rewards/discounts from the identical rollout, without calling a helper.
    for environment_index in range(config.num_parallel_envs):
        first_row = environment_index * rollout_steps
        for step in range(rollout_steps):
            start = first_row + step
            end = first_row + min(step + 3, rollout_steps)
            reward = 0.0
            penalties = np.zeros_like(one_step.penalty_features[start])
            continuation = 1.0
            for row in range(start, end):
                weight = config.gamma ** (row - start) * continuation
                reward += weight * float(one_step.base_reward[row])
                penalties += weight * np.asarray(one_step.penalty_features[row])
                continuation *= float(one_step.discount[row])
            np.testing.assert_allclose(three_step.base_reward[start], reward, atol=1e-6)
            np.testing.assert_allclose(three_step.penalty_features[start], penalties, atol=1e-6)
            # The Bellman loss supplies the remaining leading gamma.
            np.testing.assert_allclose(
                three_step.discount[start],
                continuation * config.gamma ** (end - start - 1), atol=1e-6,
            )
            np.testing.assert_array_equal(
                three_step.next_global_observation[start],
                one_step.next_global_observation[end - 1],
            )
            for group in one_step.next_observations:
                np.testing.assert_array_equal(
                    three_step.next_observations[group][start],
                    one_step.next_observations[group][end - 1],
                )
    expected_return = "rollout_return_mean" if rollout_steps < env.episode_length else "episode_return_mean"
    assert learner.metric_names[0] == expected_return
