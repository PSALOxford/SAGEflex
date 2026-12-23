"""The downloadable learner must compose with the public environment contract."""

from dataclasses import asdict, replace
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.envs import HEMS
from sageflex.algorithm_tools.configuration import load_config
from envs.test_distnet_env import _provider_for


class TerminalObservationHEMS(HEMS):
    def step_arrays(self, key, state, actions, next_profiles):
        state, transition, converged = super().step_arrays(key, state, actions, next_profiles)
        return state, transition.replace(
            terminated=jnp.asarray(True),
            truncated=jnp.asarray(False),
            discount=jnp.float32(0),
            observations=jax.tree.map(
                lambda obs: jnp.full_like(obs, jnp.nan), transition.observations,
            ),
            global_observation=jnp.full_like(transition.global_observation, jnp.nan),
        ), converged


@pytest.fixture
def tutorial_learner(request, tmp_path):
    agents = [{
        "agent_name": "home",
        "devices": [{"type": "battery", "device_name": "battery"}],
    }]
    root = Path(__file__).resolve().parents[3]
    (tmp_path / "pyproject.toml").write_text("[tool.sageflex]\n")
    (tmp_path / "algorithms").mkdir()
    (tmp_path / "algorithms/__init__.py").touch()
    (tmp_path / "conf").mkdir()
    shutil.copy(root / "demonstration_projects/ev_charging/algorithms/maddpg.py", tmp_path / "algorithms")
    path = shutil.copy(root / "docs/tutorials/examples/hems_maddpg.py", tmp_path / "conf")
    config = replace(
        load_config(path), agent_configs=agents, num_parallel_envs=2,
        hours=4, dt=1, steps_per_environment_per_update=4, total_updates=2,
        gradient_steps_per_update=1, replay_capacity=16,
        replay_batch_size=getattr(request, "param", 8),
        hidden_dims=(8, 6, 4), actor_hidden_dims=(7, 5),
        critic_hidden_dims=(9,), n_step=1,
    )
    provider = _provider_for(
        agents, episode_length=4, num_parallel_envs=2, network_requirements=(),
    )
    env = TerminalObservationHEMS(
        agent_configs=agents, hours=4, dt=1, episode_provider=provider,
    )
    try:
        learner = config.algorithm.build_learner(config, env)
        yield learner, next(provider), config
    finally:
        provider.close()


def test_maddpg_snapshot_preserves_typed_rng(tutorial_learner):
    learner, _, config = tutorial_learner
    initial = learner.initialize(jax.random.key(7, impl="rbg"))
    template = learner.initialize(jax.random.PRNGKey(0))
    restored = learner.restore_state(template, learner.serialize_state(initial))
    policy = learner.build_policy(initial)
    artifact = learner.export_policy(initial, policy.metadata)
    policy_type = type(artifact.policy_config)
    decoded = config.algorithm.decode_policy_config(
        f"{policy_type.__module__}:{policy_type.__qualname__}",
        json.loads(json.dumps(asdict(artifact.policy_config))),
    )
    loaded = config.algorithm.load_policy(
        replace(artifact, policy_config=decoded), policy.metadata,
    )
    for expected, actual in zip(
        jax.tree.leaves(initial.actor_params), jax.tree.leaves(loaded.actor_params),
    ):
        np.testing.assert_array_equal(actual, expected)
    assert loaded.hidden_dims == (7, 5)
    assert jax.random.key_impl(restored.rng) == "rbg"
    np.testing.assert_array_equal(
        jax.random.key_data(restored.rng), jax.random.key_data(initial.rng),
    )


@pytest.mark.parametrize("tutorial_learner", [1, 8], indirect=True)
def test_maddpg_terminal_observation_cannot_poison_replay_learning(tutorial_learner):
    learner, batch, config = tutorial_learner
    replay_batch_size = config.replay_batch_size
    state = learner.initialize(jax.random.PRNGKey(7))
    learned_before_empty_batch = False
    saw_learning = False
    for _ in range(12):
        previous = state
        state, metrics = learner.update(state, batch)
        assert np.isfinite(metrics.metric_values).all()
        for parameters in (state.actor_params, state.critic_params):
            assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(parameters))
        losses = dict(zip(learner.metric_names, np.asarray(metrics.metric_values)))
        if losses["actor_loss"] == losses["critic_loss"] == 0:
            # An all-padding sample must not apply old Adam momentum or move
            # the target networks. The random stream may still advance.
            for field in (
                "actor_params", "critic_params", "target_actor_params",
                "target_critic_params", "actor_opt_state", "critic_opt_state",
            ):
                for before, after in zip(
                    jax.tree.leaves(getattr(previous, field)),
                    jax.tree.leaves(getattr(state, field)),
                ):
                    np.testing.assert_array_equal(before, after)
            learned_before_empty_batch |= saw_learning
        else:
            saw_learning = True
    assert saw_learning
    if replay_batch_size == 1:
        assert learned_before_empty_batch
