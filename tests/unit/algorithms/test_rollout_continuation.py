"""Short learner updates must retain physical state and chronological profiles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms import ippo, mappo, qmix
from sageflex.envs import HEMS
from envs.test_distnet_env import _provider_for


@pytest.mark.parametrize("algorithm", (ippo.IPPO, mappo.MAPPO, qmix.QMIX), ids=lambda a: a.name)
@pytest.mark.parametrize("key_type", ("typed", "legacy"))
def test_short_rollouts_preserve_trajectory_and_checkpoint(algorithm, key_type):
    agents = [{
        "agent_name": "home",
        "devices": [{"type": "battery", "device_name": "battery"}],
    }]
    provider = _provider_for(
        agents, episode_length=7, num_parallel_envs=2, network_requirements=(),
    )
    env = HEMS(
        agent_configs=agents, hours=7, dt=1.0, action_type="discrete",
        episode_provider=provider,
    )
    profiles = next(provider)
    profiles["agent"]["import_price"] = jnp.broadcast_to(
        jnp.arange(7, dtype=jnp.float32) / 10.0, (2, 1, 7)
    )
    options = (
        dict(mixer_embedding_dim=4, mixer_hypernet_hidden_dim=4,
             replay_capacity=128, replay_batch_size=4, learning_starts=100,
             gradient_steps_per_update=1, epsilon_start=0.3, epsilon_end=0.3,
             n_step=2)
        if algorithm is qmix.QMIX
        else dict(ppo_epochs=1, num_minibatches=1, anneal_learning_rate=False)
    )
    after_six = []
    for steps in (2, 3):
        config = algorithm.config_class(
            algorithm=algorithm, environment=HEMS, agent_configs=agents,
            action_type="discrete", num_parallel_envs=2, hours=7, dt=1.0,
            hidden_dims=(4,), steps_per_environment_per_update=steps,
            training_updates=5, learning_rate=0.0, **options,
        )
        learner = algorithm.build_learner(config, env)
        key = jax.random.key(7) if key_type == "typed" else jax.random.PRNGKey(7)
        initial = learner.initialize(key)
        state, _ = learner.update(initial, profiles)
        np.testing.assert_array_equal(state.rollout_state.env_state.t, [steps, steps])

        # Save in the middle of a day, including the independent collection key.
        resumed = learner.restore_state(initial, learner.serialize_state(state))
        for _ in range(6 // steps - 1):
            state, _ = learner.update(state, profiles)
            resumed, _ = learner.update(resumed, profiles)
        assert learner.serialize_state(state) == learner.serialize_state(resumed)
        np.testing.assert_array_equal(state.rollout_state.env_state.t, [6, 6])
        np.testing.assert_allclose(
            state.rollout_state.env_state.profile_values["agent"]["import_price"],
            0.6,
        )
        after_six.append(state.rollout_state)

        # Only the seventh transition is real; fixed-shape tail entries are masked.
        state, metrics = learner.update(state, profiles)
        assert np.all(np.isfinite(metrics.metric_values))
        np.testing.assert_array_equal(state.rollout_state.env_state.t, [7, 7])
        assert not np.any(state.rollout_state.active)
        if algorithm is qmix.QMIX:
            start = 2 * 6
            np.testing.assert_array_equal(
                state.replay.valid[start:start + 2 * steps].reshape(2, steps),
                np.tile(np.arange(steps) == 0, (2, 1)),
            )
            np.testing.assert_array_equal(state.replay.discount[start:start + 2 * steps], 0.0)

        # The next batch is used only after the episode boundary.
        next_profiles = jax.tree.map(lambda x: x + 1.0, profiles)
        state, _ = learner.update(state, next_profiles)
        np.testing.assert_array_equal(state.rollout_state.env_state.t, [steps, steps])
        assert np.all(state.rollout_state.active)
        np.testing.assert_allclose(
            state.rollout_state.env_state.profile_values["agent"]["import_price"],
            1.0 + steps / 10.0,
        )

    # With fixed policy parameters, different collection boundaries must not
    # change the first six physical transitions or the collection RNG stream.
    for left, right in zip(jax.tree.leaves(after_six[0]), jax.tree.leaves(after_six[1]), strict=True):
        if jnp.issubdtype(left.dtype, jax.dtypes.prng_key):
            left, right = jax.random.key_data(left), jax.random.key_data(right)
        np.testing.assert_allclose(left, right, rtol=2e-6, atol=2e-6)
    provider.close()
