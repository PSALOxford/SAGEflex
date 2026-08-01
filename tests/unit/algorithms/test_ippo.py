from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from sageflex.algorithms.ippo import (
    IPPO_ENTRY,
    IPPOLearner,
    IPPORolloutState,
    IPPOPolicy,
    TrainingConfig,
    _apply_policy,
)
from sageflex.algorithms.api import build_env_metadata
from sageflex.algorithms.util import (
    episode_next_time_indices,
    slice_episode_step,
    sample_gaussian,
    stack_agent_obs,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs import make_env
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.types import ConstraintValues, StepCosts, TimeStep
from sageflex.types import Transition
from sageflex.utils.artifacts import save_model


EXAMPLE_DEVICE_DATA = Path("src/sageflex/data/envs/example_device_data")


def _agent_configs():
    return [
        {
            "agent_name": "home_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 8.0,
                    "max_power": 3.0,
                    "end_soc_target": 4.0,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 3.5,
                    "p_rated_ref": 3.5,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        }
    ]


def _profile_data():
    return {
        "path": EXAMPLE_DEVICE_DATA,
        "shared": {
            "agent": False,
            "demand": False,
            "solar": False,
            "heat_pump": False,
        },
    }


def _provider(episode_length: int = 96) -> GrainEpisodeProvider:
    agent_configs = _agent_configs()
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_data=_profile_data(),
        episode_length=episode_length,
        episodes_per_batch=1,
    )


@struct.dataclass
class _EarlyStopState:
    step_count: jax.Array  # int32 scalar
    stop_after: jax.Array  # int32 scalar


def _inapplicable_constraints(value: jax.Array) -> ConstraintValues:
    agent_value = {"local": (100.0 * value)[None]}
    global_value = {"global": 1000.0 * value}
    return ConstraintValues(
        normalised_agent_violations=agent_value,
        raw_agent_violations=agent_value,
        normalised_global_violations=global_value,
        raw_global_violations=global_value,
        normalised_agent_margins=agent_value,
        raw_agent_margins=agent_value,
        normalised_global_margins=global_value,
        raw_global_margins=global_value,
        agent_applicability={
            "local": jnp.zeros((1,), dtype=jnp.bool_),
        },
        global_applicability={
            "global": jnp.asarray(False, dtype=jnp.bool_),
        },
    )


class _EarlyStopEnv:
    episode_length = 4

    def step(self, key, state, actions, next_episode_step):
        del key, actions, next_episode_step
        next_count = state.step_count + jnp.asarray(1, dtype=jnp.int32)
        terminated = next_count >= state.stop_after
        next_state = state.replace(step_count=next_count)
        count_float = next_count.astype(jnp.float32)
        observation = jnp.where(terminated, jnp.nan, count_float)
        return next_state, TimeStep(
            observations={"agent": observation[None]},
            global_observation=observation[None],
            rewards={"agent": count_float},
            first=jnp.asarray(False, dtype=jnp.bool_),
            terminated=terminated,
            truncated=jnp.asarray(False, dtype=jnp.bool_),
            discount=jnp.where(terminated, 0.0, 1.0).astype(jnp.float32),
            costs=StepCosts(
                normalised_agent=count_float[None],
                original_agent=count_float[None],
                normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
                original_global_extra=jnp.asarray(7.0, dtype=jnp.float32),
            ),
            constraints=_inapplicable_constraints(count_float),
        )


class _ScalarPolicy:
    def apply(self, params, observations):
        del params
        action_means = jnp.zeros(
            observations.shape[:-1] + (1,), dtype=jnp.float32
        )
        values = observations[..., 0]
        log_stds = jnp.zeros((1,), dtype=jnp.float32)
        return action_means, values, log_stds


class _ParametricScalarPolicy:
    def apply(self, params, observations):
        action_means = params * observations[..., :1]
        values = params * observations[..., 0]
        log_stds = jnp.zeros((1,), dtype=jnp.float32)
        return action_means, values, log_stds


def test_episode_next_time_indices_respect_rollout_and_episode_lengths() -> None:
    np.testing.assert_array_equal(
        episode_next_time_indices(num_steps=3, episode_length=5),
        np.asarray([1, 2, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        episode_next_time_indices(num_steps=5, episode_length=5),
        np.asarray([1, 2, 3, 4, 4], dtype=np.int32),
    )


def test_ippo_rollout_freezes_and_zeroes_early_termination_filler() -> None:
    trainer = object.__new__(IPPOLearner)
    trainer.config = SimpleNamespace(
        action_type="continuous",
        episodes_per_batch=2,
        num_envstep_per_update=4,
        gamma=0.99,
        gae_lambda=0.95,
    )
    trainer.env = _EarlyStopEnv()
    trainer.network = _ScalarPolicy()
    trainer.is_discrete = False
    trainer.num_agents = 1
    trainer.agent_names = ("agent",)
    trainer.agent_constraint_names = ("local",)
    trainer.global_constraint_names = ("global",)
    trainer.agent_constraint_coeffs = jnp.ones((1,), dtype=jnp.float32)
    trainer.global_constraint_coeffs = jnp.ones((1,), dtype=jnp.float32)

    rollout_state = IPPORolloutState(
        env_state=_EarlyStopState(
            step_count=jnp.zeros((2,), dtype=jnp.int32),
            stop_after=jnp.asarray([1, 3], dtype=jnp.int32),
        ),
        obs_stack=jnp.zeros((1, 2, 1), dtype=jnp.float32),
        active=jnp.ones((2,), dtype=jnp.bool_),
        rng=jax.random.PRNGKey(0),
    )
    # Only the leading environment/time dimensions matter to this fake env.
    episode_batch = {
        "unused": {
            "signal": jnp.zeros((2, 4), dtype=jnp.float32),
        }
    }

    final_state, trajectory, final_values = trainer._collect_trajectories(
        params=jnp.zeros((1,), dtype=jnp.float32),
        rollout_state=rollout_state,
        episode_batch=episode_batch,
    )

    expected_valid = np.asarray(
        [
            [True, True],
            [False, True],
            [False, True],
            [False, False],
        ]
    )
    np.testing.assert_array_equal(trajectory.valid[:, 0, :], expected_valid)
    np.testing.assert_array_equal(
        trajectory.reward[:, 0, :],
        np.asarray(
            [[1.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        trajectory.discount[:, 0, :],
        np.asarray(
            [[0.0, 1.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    # Global cost is added once per environment, not once per agent.
    np.testing.assert_array_equal(
        trajectory.info["cost"],
        np.asarray(
            [[8.0, 8.0], [0.0, 9.0], [0.0, 10.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    assert float(jnp.mean(jnp.sum(trajectory.info["cost"], axis=0))) == 17.5
    # Inapplicable violations affect neither the penalty nor violation KPI.
    np.testing.assert_array_equal(
        trajectory.info["all_vio"],
        np.zeros((4, 2, 2), dtype=np.float32),
    )
    np.testing.assert_array_equal(final_state.env_state.step_count, [1, 3])
    np.testing.assert_array_equal(final_state.obs_stack[0, :, 0], [0.0, 2.0])
    np.testing.assert_array_equal(final_state.active, [False, False])
    np.testing.assert_array_equal(final_values, np.zeros((1, 2), dtype=np.float32))
    np.testing.assert_array_equal(
        trajectory.obs[:, 0, :, 0],
        np.asarray(
            [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        trajectory.value[:, 0, :],
        trajectory.obs[:, 0, :, 0],
    )
    invalid = ~trajectory.valid
    np.testing.assert_array_equal(
        jnp.where(invalid[..., None], trajectory.action, 0.0),
        jnp.zeros_like(trajectory.action),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid, trajectory.log_prob, 0.0),
        jnp.zeros_like(trajectory.log_prob),
    )
    advantages, targets = trainer._compute_advantages(
        trajectory, final_values
    )
    assert bool(jnp.all(jnp.isfinite(advantages)))
    assert bool(jnp.all(jnp.isfinite(targets)))
    np.testing.assert_array_equal(
        jnp.where(invalid, advantages, 0.0),
        jnp.zeros_like(advantages),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid, targets, 0.0),
        jnp.zeros_like(targets),
    )


def test_ippo_masked_loss_is_unchanged_by_early_termination_filler() -> None:
    trainer = object.__new__(IPPOLearner)
    trainer.network = _ScalarPolicy()
    trainer.is_discrete = False
    trainer.config = SimpleNamespace(
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
    )

    base = Transition(
        discount=jnp.asarray([1.0, 0.0], dtype=jnp.float32),
        valid=jnp.asarray([True, True], dtype=jnp.bool_),
        action=jnp.zeros((2, 1), dtype=jnp.float32),
        value=jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        reward=jnp.asarray([1.0, 2.0], dtype=jnp.float32),
        log_prob=jnp.zeros((2,), dtype=jnp.float32),
        obs=jnp.asarray([[0.0], [1.0]], dtype=jnp.float32),
        info=jnp.zeros((2,), dtype=jnp.float32),
    )
    padded = Transition(
        discount=jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        valid=jnp.asarray([True, True, False, False], dtype=jnp.bool_),
        action=jnp.zeros((4, 1), dtype=jnp.float32),
        value=jnp.asarray([0.0, 1.0, 80.0, -80.0], dtype=jnp.float32),
        reward=jnp.asarray([1.0, 2.0, 90.0, -90.0], dtype=jnp.float32),
        log_prob=jnp.asarray([0.0, 0.0, 40.0, -40.0], dtype=jnp.float32),
        obs=jnp.asarray([[0.0], [1.0], [70.0], [-70.0]], dtype=jnp.float32),
        info=jnp.zeros((4,), dtype=jnp.float32),
    )
    base_advantages = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    base_targets = jnp.asarray([0.5, 1.5], dtype=jnp.float32)
    padded_advantages = jnp.asarray([1.0, 2.0, 100.0, -100.0], dtype=jnp.float32)
    padded_targets = jnp.asarray([0.5, 1.5, 100.0, -100.0], dtype=jnp.float32)

    base_loss, base_metrics = trainer._loss_fn(
        jnp.asarray(0.0), base, base_advantages, base_targets
    )
    padded_loss, padded_metrics = trainer._loss_fn(
        jnp.asarray(0.0), padded, padded_advantages, padded_targets
    )

    np.testing.assert_allclose(padded_loss, base_loss)
    for name in base_metrics:
        np.testing.assert_allclose(padded_metrics[name], base_metrics[name])


def test_empty_minibatch_preserves_adam_momentum_and_parameters() -> None:
    trainer = object.__new__(IPPOLearner)
    trainer.network = _ParametricScalarPolicy()
    trainer.is_discrete = False
    trainer.num_agents = 1
    trainer.config = SimpleNamespace(
        clip_eps=0.2,
        vf_coef=1.0,
        ent_coef=0.0,
    )
    trainer.tx = optax.adam(0.1)

    params = jnp.asarray([0.5], dtype=jnp.float32)
    opt_state = trainer.tx.init(params)
    trajectory = Transition(
        discount=jnp.ones((1, 1), dtype=jnp.float32),
        valid=jnp.ones((1, 1), dtype=jnp.bool_),
        action=jnp.zeros((1, 1, 1), dtype=jnp.float32),
        value=jnp.zeros((1, 1), dtype=jnp.float32),
        reward=jnp.ones((1, 1), dtype=jnp.float32),
        log_prob=jnp.zeros((1, 1), dtype=jnp.float32),
        obs=jnp.ones((1, 1, 1), dtype=jnp.float32),
        info=jnp.zeros((1, 1), dtype=jnp.float32),
    )
    advantages = jnp.ones((1, 1), dtype=jnp.float32)
    targets = jnp.zeros((1, 1), dtype=jnp.float32)

    (updated_params, updated_opt_state), _ = trainer._update_minibatch(
        params,
        opt_state,
        trajectory,
        advantages,
        targets,
    )
    assert not np.array_equal(updated_params, params)

    # A normal zero-gradient Adam call would still apply the stored momentum.
    momentum_updates, _ = trainer.tx.update(
        jnp.zeros_like(updated_params),
        updated_opt_state,
        updated_params,
    )
    momentum_params = optax.apply_updates(updated_params, momentum_updates)
    assert not np.array_equal(momentum_params, updated_params)

    empty_trajectory = trajectory._replace(
        valid=jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    (final_params, final_opt_state), metrics = trainer._update_minibatch(
        updated_params,
        updated_opt_state,
        empty_trajectory,
        100.0 * advantages,
        100.0 * targets,
    )

    np.testing.assert_array_equal(final_params, updated_params)
    for final_leaf, updated_leaf in zip(
        jax.tree.leaves(final_opt_state),
        jax.tree.leaves(updated_opt_state),
        strict=True,
    ):
        np.testing.assert_array_equal(final_leaf, updated_leaf)
    for value in metrics.values():
        assert float(value) == 0.0


def test_ippo_continuous_policy_and_sampling_stay_float32_with_x64_enabled() -> None:
    with jax.enable_x64(True):
        policy = IPPOPolicy(action_dim=2, hidden_dim=4)
        variables = policy.init(
            jax.random.PRNGKey(10),
            jnp.ones((3,), dtype=jnp.float32),
        )
        action_mean, _, log_std = policy.apply(
            variables,
            jnp.ones((3,), dtype=jnp.float32),
        )
        action, log_prob = sample_gaussian(
            action_mean.astype(jnp.float64),
            log_std.astype(jnp.float64),
            jax.random.PRNGKey(11),
        )

    assert variables["params"]["log_std"].dtype == jnp.float32
    assert action.dtype == jnp.float32
    assert log_prob.dtype == jnp.float32


def test_ippo_discrete_sampling_stays_int32_with_x64_enabled() -> None:
    trainer = object.__new__(IPPOLearner)
    trainer.is_discrete = True
    logits = jnp.zeros((2, 3, 1, 5), dtype=jnp.float32)
    values = jnp.zeros((2, 3), dtype=jnp.float32)

    with jax.enable_x64(True):
        actions, log_probs = trainer._sample_actions(
            (logits, values),
            jax.random.PRNGKey(12),
        )

    assert actions.shape == (2, 3, 1)
    assert actions.dtype == jnp.int32
    assert log_probs.shape == (2, 3)
    assert log_probs.dtype == jnp.float32


def test_ippo_policy_builds_for_grouped_hems_env():
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    env = make_env(config, mode="test")
    learner = IPPOLearner(config, env)
    learner_state = learner.init(jax.random.PRNGKey(0))
    model = learner.network
    params = learner_state.params
    episode_batch = next(iter(config.episode_provider))

    initial_steps = slice_episode_step(episode_batch, 0)
    first_episode_step = jax.tree.map(lambda values: values[0], initial_steps)
    _, time_step = env.reset(
        jax.random.PRNGKey(1),
        episode_step=first_episode_step,
    )
    obs = time_step.observations
    assert env.action_spaces["home_0"].shape == (2,)
    assert obs["home_0"].shape == (16,)
    obs_stack = stack_agent_obs(obs, tuple(env.agents))
    action_means, values, log_stds = _apply_policy(model, params, obs_stack)

    assert action_means.shape[0] == env.num_agents
    assert values.shape[0] == env.num_agents
    assert log_stds.shape[0] == env.num_agents


@pytest.mark.parametrize("action_type", ("continuous", "discrete"))
@pytest.mark.parametrize("deterministic", (True, False))
def test_ippo_inference_policy_accepts_batched_time_steps(
    action_type: str,
    deterministic: bool,
) -> None:
    base_agent = _agent_configs()[0]
    agent_configs = [
        {
            **base_agent,
            "agent_name": f"home_{agent_index}",
            "devices": [dict(device) for device in base_agent["devices"]],
        }
        for agent_index in range(2)
    ]
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_data=_profile_data(),
        episode_length=96,
        episodes_per_batch=1,
    )
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        action_type=action_type,
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        test_prop=1 / 5,
        agent_configs=agent_configs,
        profile_data=_profile_data(),
        episode_provider=provider,
    )
    try:
        env = make_env(config, mode="test")
        learner = IPPOLearner(config, env)
        policy = learner.make_policy(learner.init(jax.random.PRNGKey(5)))
        episode_batch = next(iter(config.episode_provider))
        initial_step = jax.tree.map(
            lambda values: values[0],
            slice_episode_step(episode_batch, 0),
        )
        _, time_step = env.reset(
            jax.random.PRNGKey(6),
            episode_step=initial_step,
        )
        batched_time_step = jax.tree.map(
            lambda value: jnp.stack((value, value)),
            time_step,
        )

        actions, _, info = jax.jit(
            lambda step, key: policy.act(
                (),
                step,
                key,
                deterministic=deterministic,
            )
        )(batched_time_step, jax.random.PRNGKey(7))

        assert all(actions[name].shape == (2, 2) for name in env.agents)
        assert info.values.shape == (2, 2, 2)
        assert info.values.dtype == jnp.float32
    finally:
        config.episode_provider.close()


def test_ippo_rejects_unknown_activation_in_config_and_artifact() -> None:
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    try:
        env = make_env(config, mode="test")
        config.activation = "gelu"
        with pytest.raises(ValueError, match="exactly 'tanh' or 'relu'"):
            IPPOLearner(config, env)

        config.activation = "tanh"
        learner = IPPOLearner(config, env)
        learner_state = learner.init(jax.random.PRNGKey(7))
        artifact = learner.export_policy(
            learner_state,
            build_env_metadata(env),
        )
        invalid_artifact = replace(
            artifact,
            policy_config=replace(artifact.policy_config, activation="gelu"),
        )
        with pytest.raises(ValueError, match="exactly 'tanh' or 'relu'"):
            IPPO_ENTRY.load_policy(invalid_artifact, build_env_metadata(env))
    finally:
        config.episode_provider.close()


@pytest.mark.parametrize(
    "field, value, expected_error",
    (
        ("hidden_dim", True, "hidden_dim"),
        ("hidden_dim", 0, "hidden_dim"),
        ("init_log_std", np.nan, "init_log_std"),
        ("init_log_std", 1.0 + 2.0j, "init_log_std"),
    ),
)
def test_ippo_rejects_invalid_policy_hyperparameters(
    field: str,
    value,
    expected_error: str,
) -> None:
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    setattr(config, field, value)
    try:
        with pytest.raises((TypeError, ValueError), match=expected_error):
            IPPOLearner(config, make_env(config, mode="test"))
    finally:
        config.episode_provider.close()


@pytest.mark.parametrize(
    "field, value",
    (
        ("hidden_dim", True),
        ("hidden_dim", 0),
        ("init_log_std", np.nan),
        ("init_log_std", 1.0 + 2.0j),
    ),
)
def test_ippo_artifact_rejects_invalid_policy_hyperparameters(
    field: str,
    value,
) -> None:
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    try:
        env = make_env(config, mode="test")
        learner = IPPOLearner(config, env)
        learner_state = learner.init(jax.random.PRNGKey(8))
        metadata = build_env_metadata(env)
        artifact = learner.export_policy(learner_state, metadata)
        invalid_artifact = replace(
            artifact,
            policy_config=replace(
                artifact.policy_config,
                **{field: value},
            ),
        )
        with pytest.raises((TypeError, ValueError), match=field):
            IPPO_ENTRY.load_policy(invalid_artifact, metadata)
    finally:
        config.episode_provider.close()


def test_saved_checkpoint_reproduces_policy_evaluation(tmp_path):
    """The Phase 0 checkpoint path must preserve deterministic policy outputs."""
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    env = make_env(config, mode="test")
    learner = IPPOLearner(config, env)
    learner_state = learner.init(jax.random.PRNGKey(10))
    model = learner.network
    params = learner_state.params
    episode_batch = next(iter(config.episode_provider))
    initial_step = jax.tree.map(
        lambda values: values[0],
        slice_episode_step(episode_batch, 0),
    )
    _, time_step = env.reset(
        jax.random.PRNGKey(11),
        episode_step=initial_step,
    )
    observations = time_step.observations
    # Public observations stack to float32 (A, O) before policy application.
    observation_batch = stack_agent_obs(observations, tuple(env.agents))
    expected_outputs = _apply_policy(model, params, observation_batch)

    checkpoint_path, _ = save_model(params, "phase0_ippo", str(tmp_path))
    payload = Path(checkpoint_path).read_bytes()
    artifact = learner.export_policy(learner_state, build_env_metadata(env))
    artifact = artifact.__class__(
        algorithm=artifact.algorithm,
        payload=payload,
        policy_config=artifact.policy_config,
    )
    restored_policy = IPPO_ENTRY.load_policy(artifact, build_env_metadata(env))
    _, _, info = restored_policy.act(
        (),
        time_step,
        jax.random.PRNGKey(12),
        deterministic=True,
    )
    restored_outputs = _apply_policy(
        restored_policy.network,
        restored_policy.parameters,
        observation_batch,
    )

    for expected, restored in zip(expected_outputs, restored_outputs, strict=True):
        np.testing.assert_array_equal(restored, expected)
    assert info.values.shape == (env.num_agents, 2)


def test_ippo_learner_runs_multiple_updates():
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=3,
        ppo_epochs=1,
        num_minibatches=1,
        print_every=2,
        test_prop=1 / 5,
        constraint_coeffs={
            "soc_step": 1.5,
            "soc_end": 2.5,
            "temp_step": 3.5,
            "temp_end": 4.5,
            "substation": 5.5,
        },
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    provider = config.episode_provider
    provider.set_split("train")
    env = make_env(config, mode="train")
    trainer = IPPOLearner(config, env)
    np.testing.assert_allclose(
        np.asarray(trainer.agent_constraint_coeffs),
        np.array([1.5, 2.5, 3.5, 4.5, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(trainer.global_constraint_coeffs),
        np.array([5.5, 0.0], dtype=np.float32),
    )
    state = trainer.init(jax.random.PRNGKey(config.seed))
    iterator = iter(provider)
    metrics = []
    for _ in range(config.num_primal_steps):
        state, update_metrics = trainer.learn_chunk(state, next(iterator))
        metrics.append(update_metrics.values)

    history = jnp.stack(metrics)
    assert history.shape == (3, len(trainer.metric_names))
    assert bool(jnp.all(jnp.isfinite(history)))
    assert int(state.update_count) == 3
    assert len(jax.tree_util.tree_leaves(state.params)) > 0


@pytest.mark.parametrize("print_every", [0, -1])
def test_ippo_entry_rejects_nonpositive_print_interval(print_every):
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=2,
        num_primal_steps=2,
        ppo_epochs=1,
        num_minibatches=1,
        print_every=print_every,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    with pytest.raises(ValueError, match="print_every must be a positive integer"):
        env = make_env(config, mode="train")
        IPPO_ENTRY.build(config, env)


def test_ippo_compact_batch_is_dynamic_across_jit_calls():
    config = TrainingConfig(
        env_name="hems",
        network_name="hems",
        episodes_per_batch=1,
        episode_length=96,
        num_envstep_per_update=4,
        num_primal_steps=1,
        ppo_epochs=1,
        num_minibatches=1,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
    )
    provider = config.episode_provider
    provider.set_split("train")
    env = make_env(config, mode="train")
    trainer = IPPOLearner(config, env)
    state = trainer.init(jax.random.PRNGKey(config.seed))
    batch_a = next(iter(provider))
    batch_b = jax.tree.map(lambda values: values, batch_a)
    batch_b["demand"]["demand"] = (
        batch_b["demand"]["demand"] + jnp.float32(2.0)
    )

    rollout_key = jax.random.PRNGKey(123)
    state_a = jax.jit(trainer._init_rollout_state)(rollout_key, batch_a)
    state_b = jax.jit(trainer._init_rollout_state)(rollout_key, batch_b)
    assert not any(
        name.endswith("_ts") for name in state_a.env_state.__dataclass_fields__
    )

    collect = jax.jit(trainer._collect_trajectories)
    _, traj_a, _ = collect(
        state.params,
        state_a,
        batch_a,
    )
    _, traj_b, _ = collect(
        state.params,
        state_b,
        batch_b,
    )
    assert not np.allclose(
        np.asarray(traj_a.info["cost"]),
        np.asarray(traj_b.info["cost"]),
    )


def test_ippo_episode_provider_samples_with_replacement_for_large_batches():
    provider = _provider()
    provider.episodes_per_batch = 999

    batch = next(iter(provider))

    assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
    assert batch["agent"]["import_price"].shape == (999, 1, 96)
    assert batch["demand"]["demand"].shape == (999, 1, 96)
    assert batch["solar"]["solar"].shape == (999, 1, 96)
    assert batch["heat_pump"]["outdoor_temp"].shape == (999, 1, 96)
