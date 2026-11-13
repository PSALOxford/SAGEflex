"""Public learner updates and snapshots preserve JAX PRNG key semantics."""

from dataclasses import asdict, replace
import json

from flax import serialization
import jax
import numpy as np
import pytest

from sageflex.algorithms import gradma, gradmap, ippo, mappo, qmix
from sageflex.algorithms.api import build_environment_metadata
from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.envs import HEMS
from envs.test_distnet_env import _provider_for


@pytest.mark.parametrize(
    ("module", "definition", "implementation"),
    (
        (ippo, ippo.IPPO, "threefry2x32"),
        (mappo, mappo.MAPPO, "threefry2x32"),
        (qmix, qmix.QMIX, "threefry2x32"),
        (gradma, gradma.GRADMA, "threefry2x32"),
        (gradmap, gradmap.GRADMAP, "threefry2x32"),
        (gradmap, gradmap.GRADMAP, "rbg"),
    ),
    ids=("ippo", "mappo", "qmix", "gradma", "gradmap", "gradmap-rbg"),
)
def test_learner_preserves_typed_keys_and_legacy_checkpoints(
    module,
    definition,
    implementation,
) -> None:
    """Cover each distinct rollout and a non-default four-word PRNG implementation."""
    agents = [
        {
            "agent_name": "home",
            "devices": [
                {"type": "battery", "device_name": "battery"},
                {"type": "gen", "device_name": "generator"},
            ],
        }
    ]
    action_type = "discrete" if module in (ippo, mappo, qmix) else "continuous"
    provider = _provider_for(
        agents,
        episode_length=2,
        num_parallel_envs=2,
        network_requirements=(),
    )
    env = HEMS(
        agent_configs=agents,
        hours=2,
        dt=1,
        action_type=action_type,
        episode_provider=provider,
    )
    options = {}
    if module in (ippo, mappo):
        options = {
            "ppo_epochs": 1,
            "actor_hidden_dims": (7, 5),
            "critic_hidden_dims": (9,),
        }
    elif module is qmix:
        options = {
            "replay_capacity": 8,
            "replay_batch_size": 4,
            "learning_starts": 4,
            "gradient_steps_per_update": 1,
            "mixer_embedding_dim": 4,
            "mixer_hypernet_hidden_dim": 4,
        }
    elif module is gradmap:
        options = {"proximal_updates": 2, "actor_hidden_dims": (7, 5)}
    if module is gradma:
        options["actor_hidden_dims"] = (7, 5)
    config = module.TrainingConfig(
        algorithm=definition,
        environment=HEMS,
        action_type=action_type,
        agent_configs=agents,
        num_parallel_envs=2,
        hours=2,
        dt=1,
        steps_per_environment_per_update=2,
        training_updates=2,
        hidden_dims=(8, 6, 4),
        **options,
    )
    learner = definition.build_learner(config, env)
    batch = next(provider)
    initial = learner.initialize(jax.random.key(7, impl=implementation))
    updated, metrics = learner.update(initial, batch)
    assert np.all(np.isfinite(metrics.metric_values))

    # The saved implementation wins even when the restore template uses another
    # key representation or the default threefry implementation instead of RBG.
    legacy_template = learner.initialize(jax.random.PRNGKey(7))
    restored = learner.restore_state(legacy_template, learner.serialize_state(updated))
    assert restored.rng.dtype == updated.rng.dtype
    assert jax.random.key_impl(restored.rng) == implementation
    np.testing.assert_array_equal(
        jax.random.key_data(restored.rng),
        jax.random.key_data(updated.rng),
    )
    continued, continued_metrics = learner.update(updated, batch)
    resumed, resumed_metrics = learner.update(restored, batch)
    for expected, actual in zip(
        jax.tree.leaves(continued),
        jax.tree.leaves(resumed),
        strict=True,
    ):
        if jax.dtypes.issubdtype(expected.dtype, jax.dtypes.prng_key):
            expected, actual = (
                jax.random.key_data(expected),
                jax.random.key_data(actual),
            )
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        resumed_metrics.metric_values, continued_metrics.metric_values
    )

    # Existing uint32-key snapshots remain byte-compatible. Updating typed and
    # legacy threefry keys must also draw exactly the same rollout random stream.
    legacy_bytes = serialization.to_bytes(legacy_template)
    assert learner.serialize_state(legacy_template) == legacy_bytes
    legacy_restored = learner.restore_state(initial, legacy_bytes)

    # Saved policies and restored learner parameters can be closed over by JIT,
    # not only passed as dynamic arguments by the built-in evaluator.
    metadata = build_environment_metadata(env)
    _, time_step = env.reset(
        jax.random.key(11),
        jax.tree.map(lambda leaf: leaf[0], slice_episode_step(batch, 0)),
    )
    original = learner.build_policy(legacy_template)
    expected_actions, _, _ = original.act(
        (),
        time_step,
        jax.random.key(12),
        deterministic=True,
    )
    artifact = learner.export_policy(legacy_template, metadata)
    config_type = type(artifact.policy_config)
    decoded = definition.decode_policy_config(
        f"{config_type.__module__}:{config_type.__qualname__}",
        json.loads(json.dumps(asdict(artifact.policy_config))),
    )
    loaded = definition.load_policy(replace(artifact, policy_config=decoded), metadata)
    for policy in (loaded, learner.build_policy(legacy_restored)):
        actual_actions, _, _ = jax.jit(
            lambda step: policy.act((), step, jax.random.key(12), deterministic=True)
        )(time_step)
        for agent in env.agents:
            np.testing.assert_allclose(
                actual_actions[agent], expected_actions[agent], atol=1e-6
            )

    legacy_updated, legacy_metrics = learner.update(legacy_restored, batch)
    if implementation == "threefry2x32":
        for expected, actual in zip(
            jax.tree.leaves(updated.params),
            jax.tree.leaves(legacy_updated.params),
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            legacy_metrics.metric_values, metrics.metric_values
        )
