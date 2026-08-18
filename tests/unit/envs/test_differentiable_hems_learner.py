"""Algorithm integration tests for the certified direct-gradient learner."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.api import build_environment_metadata
from sageflex.algorithms.differentiable_hems import (
    DIFFERENTIABLE_HEMS_DEFINITION,
    DifferentiableHEMSLearner,
    TrainingConfig,
)
from sageflex.algorithms.tools.rollout import slice_episode_step
from sageflex.envs.tools.differentiability import HEMS_CERTIFIED_INITIAL_STATE

from .test_distnet_env import _single_agent_env
from .test_hems_differentiability import _full_fleet_env


def _config(**overrides) -> TrainingConfig:
    values = {
        "num_parallel_envs": 1,
        "num_agents": 1,
        "hours": 4,
        "dt": 1.0,
        "training_updates": 2,
        "learning_rate": 1e-3,
        "reward_coefficient": 0.0,
        "margin_coefficients": {"substation_kW": 1.0},
    }
    values.update(overrides)
    return TrainingConfig(**values)


def test_direct_gradient_learner_uses_finite_raw_margin_gradients() -> None:
    env = _full_fleet_env()
    learner = DifferentiableHEMSLearner(_config(), env)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    episode_batch = next(iter(env.episode_provider))

    def certified_outputs(logits):
        reward_sum, margin_sums = learner.rollout_totals(
            logits,
            episode_batch,
            jax.random.PRNGKey(1),
        )
        return jnp.concatenate((reward_sum[None], margin_sums))

    probe_logits = jnp.asarray([[0.1, -0.6, 0.0]], dtype=jnp.float32)
    outputs = certified_outputs(probe_logits)
    output_jacobian = jax.jacrev(certified_outputs)(probe_logits)
    assert outputs.shape == (7,)
    assert outputs.dtype == jnp.float32
    assert output_jacobian.shape == (7, 1, 3)
    assert output_jacobian.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(output_jacobian)))
    assert bool(jnp.all(jnp.linalg.norm(output_jacobian, axis=(1, 2)) > 0.0))

    gradients = jax.grad(
        lambda logits: learner._objective(
            logits,
            episode_batch,
            jax.random.PRNGKey(1),
        )[0]
    )(learner_state.action_logits)
    assert gradients.shape == (1, 3)
    assert gradients.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(gradients)))
    assert float(jnp.linalg.norm(gradients)) > 0.0

    next_state, metrics = learner.update(learner_state, episode_batch)
    assert metrics.metric_values.shape == (len(learner.metric_names),)
    assert metrics.metric_values.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(metrics.metric_values)))
    assert int(next_state.update_count) == 1
    assert not np.array_equal(next_state.action_logits, learner_state.action_logits)


def test_exported_direct_gradient_policy_round_trips_without_a_learner() -> None:
    env = _full_fleet_env()
    learner = DifferentiableHEMSLearner(_config(), env)
    learner_state = learner.initialize(jax.random.PRNGKey(2)).replace(
        action_logits=jnp.asarray([[0.1, -0.2, 0.3]], dtype=jnp.float32)
    )
    metadata = build_environment_metadata(env)
    artifact = learner.export_policy(learner_state, metadata)
    policy = DIFFERENTIABLE_HEMS_DEFINITION.load_policy(artifact, metadata)

    episode_batch = next(iter(env.episode_provider))
    initial_step = jax.tree.map(
        lambda values: values[0],
        slice_episode_step(episode_batch, 0),
    )
    _, time_step = env.reset_from_state(
        jax.random.PRNGKey(3),
        initial_step,
        tuple(
            jnp.asarray(values, dtype=jnp.float32)
            for values in HEMS_CERTIFIED_INITIAL_STATE
        ),
    )
    actions, policy_state, info = policy.act(
        (),
        time_step,
        jax.random.PRNGKey(4),
        deterministic=True,
    )

    np.testing.assert_allclose(
        actions["home"],
        jnp.tanh(learner_state.action_logits[0]),
    )
    assert policy_state == ()
    assert info.agent_diagnostics.shape == (1, 0)


def test_direct_gradient_definition_rejects_distnet_before_jit() -> None:
    env = _single_agent_env()
    config = _config(hours=env.hours, dt=env.dt)

    with pytest.raises(ValueError) as error:
        DIFFERENTIABLE_HEMS_DEFINITION.build_learner(config, env)

    message = str(error.value)
    assert "DistNet-v0/pending" in message
    assert "continuous_actions->raw_signed_constraint_margins" in message


@pytest.mark.parametrize(
    "overrides, expected_error",
    (
        ({"algorithm": "ippo"}, "expects algorithm"),
        ({"action_type": "discrete"}, "action_type must match"),
        ({"num_agents": 2}, "num_agents must match"),
        ({"num_agents": True}, "num_agents must match"),
        ({"hours": 8, "dt": 1.0}, "episode_length must match"),
    ),
)
def test_direct_gradient_config_must_name_the_resolved_algorithm_and_action(
    overrides: dict,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        DifferentiableHEMSLearner(_config(**overrides), _full_fleet_env())


@pytest.mark.parametrize(
    "overrides, expected_error",
    (
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"num_parallel_envs": True}, "num_parallel_envs"),
        ({"learning_rate": np.inf}, "learning_rate"),
        ({"learning_rate": 1.0 + 2.0j}, "learning_rate"),
        ({"reward_coefficient": np.nan}, "reward_coefficient"),
        (
            {"margin_coefficients": {"substation_kW": np.inf}},
            "margin_coefficients",
        ),
    ),
)
def test_direct_gradient_config_rejects_nonfinite_runtime_scalars(
    overrides: dict,
    expected_error: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=expected_error):
        DifferentiableHEMSLearner(_config(**overrides), _full_fleet_env())
