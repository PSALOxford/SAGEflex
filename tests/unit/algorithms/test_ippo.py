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
    IPPO_DEFINITION,
    IPPOExecutionGroup,
    IPPOLearner,
    IPPORolloutState,
    IPPOPolicy,
    TrainingConfig,
    _apply_policy,
)
from sageflex.algorithms.api import build_environment_metadata
from sageflex.algorithms.mappo import MAPPO_DEFINITION
from sageflex.algorithms.tools.rollout import (
    episode_next_time_indices,
    slice_episode_step,
    sample_gaussian,
    stack_agent_observations,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs import HEMS, build_environment
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.types import ConstraintValues, StepCosts, TimeStep
from sageflex.types import Transition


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


def _profile_data(dataset_path: Path):
    return {
        "path": dataset_path,
        "assignment": {
            "agents": "unique",
            "devices": {
                "demand": "unique",
                "solar": "unique",
                "heat_pump": "unique",
            },
            "network": {},
        },
        "assignment_seed": 42,
    }


def _shared_profile_data(dataset_path: Path):
    return {
        "path": dataset_path,
        "assignment": {
            "agents": "shared",
            "devices": {
                "demand": "shared",
                "solar": "shared",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 42,
    }


def _provider(
    dataset_path: Path,
    episode_length: int = 96,
) -> GrainEpisodeProvider:
    agent_configs = _agent_configs()
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=_profile_data(dataset_path),
        episode_length=episode_length,
        num_parallel_envs=1,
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
                raw_agent=count_float[None],
                normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
                raw_global_extra=jnp.asarray(7.0, dtype=jnp.float32),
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


def _single_agent_execution_group() -> IPPOExecutionGroup:
    return IPPOExecutionGroup(
        key="group_0",
        agent_names=("agent",),
        agent_indices=(0,),
        parameter_indices=(0,),
        num_parameters=1,
        observation_dim=1,
        action_dim=1,
        action_cardinalities=(),
    )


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
        num_parallel_envs=2,
        steps_per_environment_per_update=4,
        gamma=0.99,
        gae_lambda=0.95,
    )
    trainer.env = _EarlyStopEnv()
    trainer.networks = (_ScalarPolicy(),)
    trainer.execution_groups = (_single_agent_execution_group(),)
    trainer.is_discrete = False
    trainer.num_agents = 1
    trainer.agent_names = ("agent",)
    trainer.agent_constraint_names = ("local",)
    trainer.global_constraint_names = ("global",)
    trainer.agent_constraint_count = 1

    rollout_state = IPPORolloutState(
        env_state=_EarlyStopState(
            step_count=jnp.zeros((2,), dtype=jnp.int32),
            stop_after=jnp.asarray([1, 3], dtype=jnp.int32),
        ),
        observations={
            "group_0": jnp.zeros((1, 2, 1), dtype=jnp.float32),
        },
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
        params={"group_0": jnp.zeros((1,), dtype=jnp.float32)},
        rollout_state=rollout_state,
        episode_batch=episode_batch,
        constraint_penalties=jnp.ones((2,), dtype=jnp.float32),
    )

    expected_valid = np.asarray(
        [
            [True, True],
            [False, True],
            [False, True],
            [False, False],
        ]
    )
    np.testing.assert_array_equal(
        trajectory.valid["group_0"][:, 0, :],
        expected_valid,
    )
    np.testing.assert_array_equal(
        trajectory.reward["group_0"][:, 0, :],
        np.asarray(
            [[1.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        trajectory.discount["group_0"][:, 0, :],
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
    np.testing.assert_array_equal(
        final_state.observations["group_0"][0, :, 0],
        [0.0, 2.0],
    )
    np.testing.assert_array_equal(final_state.active, [False, False])
    np.testing.assert_array_equal(
        final_values["group_0"],
        np.zeros((1, 2), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        trajectory.obs["group_0"][:, 0, :, 0],
        np.asarray(
            [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        trajectory.value["group_0"][:, 0, :],
        trajectory.obs["group_0"][:, 0, :, 0],
    )
    invalid = ~trajectory.valid["group_0"]
    np.testing.assert_array_equal(
        jnp.where(
            invalid[..., None],
            trajectory.action["group_0"],
            0.0,
        ),
        jnp.zeros_like(trajectory.action["group_0"]),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid, trajectory.log_prob["group_0"], 0.0),
        jnp.zeros_like(trajectory.log_prob["group_0"]),
    )
    advantages, targets = trainer._compute_advantages(
        trajectory, final_values
    )
    assert bool(jnp.all(jnp.isfinite(advantages["group_0"])))
    assert bool(jnp.all(jnp.isfinite(targets["group_0"])))
    np.testing.assert_array_equal(
        jnp.where(invalid, advantages["group_0"], 0.0),
        jnp.zeros_like(advantages["group_0"]),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid, targets["group_0"], 0.0),
        jnp.zeros_like(targets["group_0"]),
    )


def test_ippo_masked_loss_is_unchanged_by_early_termination_filler() -> None:
    trainer = object.__new__(IPPOLearner)
    trainer.is_discrete = False
    trainer.config = SimpleNamespace(
        clip_epsilon=0.2,
        value_loss_coefficient=0.5,
        entropy_coefficient=0.01,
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

    base_loss, base_metrics = trainer._loss(
        _ScalarPolicy(),
        jnp.asarray(0.0),
        base,
        base_advantages,
        base_targets,
    )
    padded_loss, padded_metrics = trainer._loss(
        _ScalarPolicy(),
        jnp.asarray(0.0),
        padded,
        padded_advantages,
        padded_targets,
    )

    np.testing.assert_allclose(padded_loss, base_loss)
    for name in base_metrics:
        np.testing.assert_allclose(padded_metrics[name], base_metrics[name])


def test_empty_minibatch_preserves_adam_momentum_and_parameters() -> None:
    trainer = object.__new__(IPPOLearner)
    trainer.networks = (_ParametricScalarPolicy(),)
    trainer.execution_groups = (_single_agent_execution_group(),)
    trainer.is_discrete = False
    trainer.num_agents = 1
    trainer.config = SimpleNamespace(
        clip_epsilon=0.2,
        value_loss_coefficient=1.0,
        entropy_coefficient=0.0,
    )
    trainer.optimizer = optax.adam(0.1)

    params = {"group_0": jnp.asarray([0.5], dtype=jnp.float32)}
    opt_state = trainer.optimizer.init(params)
    trajectory = {
        "group_0": Transition(
            discount=jnp.ones((1, 1), dtype=jnp.float32),
            valid=jnp.ones((1, 1), dtype=jnp.bool_),
            action=jnp.zeros((1, 1, 1), dtype=jnp.float32),
            value=jnp.zeros((1, 1), dtype=jnp.float32),
            reward=jnp.ones((1, 1), dtype=jnp.float32),
            log_prob=jnp.zeros((1, 1), dtype=jnp.float32),
            obs=jnp.ones((1, 1, 1), dtype=jnp.float32),
            info=jnp.zeros((1, 1), dtype=jnp.float32),
        )
    }
    advantages = {"group_0": jnp.ones((1, 1), dtype=jnp.float32)}
    targets = {"group_0": jnp.zeros((1, 1), dtype=jnp.float32)}

    (updated_params, updated_opt_state), _ = trainer._update_minibatch(
        params,
        opt_state,
        trajectory,
        advantages,
        targets,
    )
    assert not np.array_equal(
        updated_params["group_0"],
        params["group_0"],
    )

    # A normal zero-gradient Adam call would still apply the stored momentum.
    momentum_updates, _ = trainer.optimizer.update(
        jax.tree.map(jnp.zeros_like, updated_params),
        updated_opt_state,
        updated_params,
    )
    momentum_params = optax.apply_updates(updated_params, momentum_updates)
    assert not np.array_equal(
        momentum_params["group_0"],
        updated_params["group_0"],
    )

    empty_trajectory = {
        "group_0": trajectory["group_0"]._replace(
            valid=jnp.zeros((1, 1), dtype=jnp.bool_),
        )
    }
    (final_params, final_opt_state), metrics = trainer._update_minibatch(
        updated_params,
        updated_opt_state,
        empty_trajectory,
        jax.tree.map(lambda value: 100.0 * value, advantages),
        jax.tree.map(lambda value: 100.0 * value, targets),
    )

    np.testing.assert_array_equal(
        final_params["group_0"],
        updated_params["group_0"],
    )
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


def test_ippo_policy_builds_for_grouped_hems_env(verified_profile_data: Path):
    provider = _provider(verified_profile_data)
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=1,
        ppo_epochs=1,
        test_fraction=1 / 5,
        agent_configs=_agent_configs(),
        profile_assignments=_profile_data(verified_profile_data),
    )
    env = build_environment(config, data_split="test", episode_provider=provider)
    learner = IPPOLearner(config, env)
    learner_state = learner.initialize(jax.random.PRNGKey(0))
    group = learner.execution_groups[0]
    model = learner.networks[0]
    params = learner_state.params[group.key]
    episode_batch = next(iter(provider))

    initial_steps = slice_episode_step(episode_batch, 0)
    first_episode_step = jax.tree.map(lambda values: values[0], initial_steps)
    _, time_step = env.reset(
        jax.random.PRNGKey(1),
        episode_step=first_episode_step,
    )
    obs = time_step.observations
    assert env.action_spaces["home_0"].shape == (2,)
    assert obs["home_0"].shape == (16,)
    obs_stack = stack_agent_observations(obs, tuple(env.agents))
    action_means, values, log_stds = _apply_policy(
        model,
        params,
        obs_stack,
        group.parameter_indices,
    )

    assert action_means.shape[0] == env.num_agents
    assert values.shape[0] == env.num_agents
    assert log_stds.shape[0] == env.num_agents
    provider.close()


def test_ippo_exact_shape_groups_support_explicit_parameter_sharing(
    verified_profile_data: Path,
):
    full_home = _agent_configs()[0]
    battery_devices = [
        dict(device)
        for device in full_home["devices"]
        if device["type"] != "heat_pump"
    ]
    agent_configs = [
        {
            "agent_name": "battery_0",
            "devices": [dict(device) for device in battery_devices],
        },
        {
            "agent_name": "battery_1",
            "devices": [dict(device) for device in battery_devices],
        },
        {
            "agent_name": "hybrid_0",
            "devices": [dict(device) for device in full_home["devices"]],
        },
        {
            "agent_name": "hybrid_1",
            "devices": [dict(device) for device in full_home["devices"]],
        },
    ]
    profile_assignments = _shared_profile_data(verified_profile_data)
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_assignments=profile_assignments,
        episode_length=96,
        num_parallel_envs=1,
    )
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=1,
        ppo_epochs=1,
        test_fraction=1 / 5,
        agent_parameter_groups={
            "battery_0": "shared_battery",
            "battery_1": "shared_battery",
        },
        agent_configs=agent_configs,
        profile_assignments=profile_assignments,
    )
    try:
        provider.set_split("train")
        env = build_environment(config, data_split="train", episode_provider=provider)
        with pytest.raises(ValueError, match="spans incompatible agents"):
            IPPOLearner(
                replace(
                    config,
                    agent_parameter_groups={
                        "battery_0": "invalid_shared_group",
                        "hybrid_0": "invalid_shared_group",
                    },
                ),
                env,
            )
        learner = IPPOLearner(config, env)
        assert tuple(
            (group.observation_dim, group.action_dim)
            for group in learner.execution_groups
        ) == ((8, 1), (16, 2))
        assert learner.execution_groups[0].parameter_indices == (0, 0)
        assert learner.execution_groups[0].num_parameters == 1
        assert learner.execution_groups[1].parameter_indices == (0, 1)
        assert learner.execution_groups[1].num_parameters == 2

        state = learner.initialize(jax.random.PRNGKey(17))
        state, metrics = learner.update(state, next(iter(provider)))
        assert bool(jnp.all(jnp.isfinite(metrics.metric_values)))

        episode_batch = next(iter(provider))
        first_step = jax.tree.map(
            lambda value: value[0],
            slice_episode_step(episode_batch, 0),
        )
        _, time_step = env.reset(jax.random.PRNGKey(18), first_step)
        policy = learner.build_policy(state)
        actions, _, info = jax.jit(
            lambda step: policy.act(
                (),
                step,
                jax.random.PRNGKey(19),
                deterministic=True,
            )
        )(time_step)
        assert actions["battery_0"].shape == (1,)
        assert actions["battery_1"].shape == (1,)
        assert actions["hybrid_0"].shape == (2,)
        assert actions["hybrid_1"].shape == (2,)
        assert info.agent_diagnostics.shape == (4, 2)

        artifact = learner.export_policy(state, build_environment_metadata(env))
        restored = IPPO_DEFINITION.load_policy(artifact, build_environment_metadata(env))
        restored_actions, _, _ = restored.act(
            (),
            time_step,
            jax.random.PRNGKey(20),
            deterministic=True,
        )
        for agent_name in env.agents:
            np.testing.assert_allclose(
                restored_actions[agent_name],
                actions[agent_name],
                rtol=1e-6,
                atol=1e-7,
            )
    finally:
        provider.close()


@pytest.mark.parametrize("definition", (IPPO_DEFINITION, MAPPO_DEFINITION), ids=("ippo", "mappo"))
def test_ppo_inference_preserves_unsquashed_mean_commands(
    definition, verified_profile_data: Path,
) -> None:
    """Evaluation must not change commands seen by action-dependent hooks."""
    provider = _provider(verified_profile_data)
    config = definition.config_class(
        algorithm=definition, environment=HEMS, action_type="continuous",
        agent_configs=_agent_configs(), num_parallel_envs=1,
        steps_per_environment_per_update=2, training_updates=1,
        ppo_epochs=1, profile_assignments=_profile_data(verified_profile_data),
    )
    try:
        env = build_environment(config, data_split="train", episode_provider=provider)
        learner = definition.build_learner(config, env)
        state = learner.initialize(jax.random.key(5))
        means = jnp.asarray([1.75, -1.5], dtype=jnp.float32)
        parameters = jax.tree.map(lambda parameter: parameter, state.params)
        for group_parameters in parameters.values():
            actor = group_parameters["params"]
            actor["Dense_2"]["kernel"] = jnp.zeros_like(actor["Dense_2"]["kernel"])
            actor["Dense_2"]["bias"] = jnp.broadcast_to(means, actor["Dense_2"]["bias"].shape)
            actor["log_std"] = jnp.full_like(actor["log_std"], -15.0)
        state = state.replace(params=parameters)
        episode_step = jax.tree.map(
            lambda leaf: leaf[0], slice_episode_step(next(iter(provider)), 0),
        )
        _, time_step = env.reset(jax.random.key(6), episode_step)
        metadata = build_environment_metadata(env)
        policy = learner.build_policy(state)
        restored = definition.load_policy(learner.export_policy(state, metadata), metadata)
        for controller in (policy, restored):
            actions, _, diagnostics = jax.jit(
                lambda step: controller.act((), step, jax.random.key(7), deterministic=True)
            )(time_step)
            np.testing.assert_array_equal(actions["home_0"], means)
            assert np.all(np.isfinite(diagnostics.agent_diagnostics))
        stochastic_actions, _, _ = policy.act(
            (), time_step, jax.random.key(8), deterministic=False,
        )
        np.testing.assert_allclose(stochastic_actions["home_0"], means, atol=2e-6)
    finally:
        provider.close()


@pytest.mark.parametrize("action_type", ("continuous", "discrete"))
@pytest.mark.parametrize("deterministic", (True, False))
def test_ippo_inference_policy_accepts_batched_time_steps(
    action_type: str,
    deterministic: bool,
    verified_profile_data: Path,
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
        profile_assignments=_shared_profile_data(verified_profile_data),
        episode_length=96,
        num_parallel_envs=1,
    )
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        action_type=action_type,
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=1,
        ppo_epochs=1,
        test_fraction=1 / 5,
        agent_configs=agent_configs,
        profile_assignments=_shared_profile_data(verified_profile_data),
    )
    try:
        env = build_environment(config, data_split="test", episode_provider=provider)
        learner = IPPOLearner(config, env)
        policy = learner.build_policy(learner.initialize(jax.random.PRNGKey(5)))
        episode_batch = next(iter(provider))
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
        assert info.agent_diagnostics.shape == (2, 2, 2)
        assert info.agent_diagnostics.dtype == jnp.float32
    finally:
        provider.close()


def test_ippo_rejects_unknown_activation_in_config_and_artifact(
    verified_profile_data: Path,
) -> None:
    provider = _provider(verified_profile_data)
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=1,
        ppo_epochs=1,
        test_fraction=1 / 5,
        agent_configs=_agent_configs(),
        profile_assignments=_profile_data(verified_profile_data),
    )
    try:
        env = build_environment(config, data_split="test", episode_provider=provider)
        with pytest.raises(ValueError, match="exactly 'tanh' or 'relu'"):
            IPPOLearner(replace(config, activation="gelu"), env)

        learner = IPPOLearner(config, env)
        learner_state = learner.initialize(jax.random.PRNGKey(7))
        artifact = learner.export_policy(
            learner_state,
            build_environment_metadata(env),
        )
        invalid_artifact = replace(
            artifact,
            policy_config=replace(artifact.policy_config, activation="gelu"),
        )
        with pytest.raises(ValueError, match="exactly 'tanh' or 'relu'"):
            IPPO_DEFINITION.load_policy(invalid_artifact, build_environment_metadata(env))
    finally:
        provider.close()


@pytest.mark.parametrize(
    "field, value, expected_error",
    (
        ("hidden_dim", True, "hidden_dim"),
        ("hidden_dim", 0, "hidden_dim"),
        ("initial_log_std", np.nan, "initial_log_std"),
        ("initial_log_std", 1.0 + 2.0j, "initial_log_std"),
    ),
)
def test_ippo_rejects_invalid_policy_hyperparameters(
    field: str,
    value,
    expected_error: str,
    verified_profile_data: Path,
) -> None:
    provider = _provider(verified_profile_data)
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=1,
        ppo_epochs=1,
        test_fraction=1 / 5,
        agent_configs=_agent_configs(),
        profile_assignments=_profile_data(verified_profile_data),
    )
    invalid_config = replace(config, **{field: value})
    try:
        with pytest.raises((TypeError, ValueError), match=expected_error):
            env = build_environment(config, data_split="test", episode_provider=provider)
            IPPOLearner(invalid_config, env)
    finally:
        provider.close()


@pytest.mark.parametrize(
    "field, value",
    (
        ("hidden_dim", True),
        ("hidden_dim", 0),
        ("initial_log_std", np.nan),
        ("initial_log_std", 1.0 + 2.0j),
    ),
)
def test_ippo_artifact_rejects_invalid_policy_hyperparameters(
    field: str,
    value,
    verified_profile_data: Path,
) -> None:
    provider = _provider(verified_profile_data)
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=1,
        ppo_epochs=1,
        test_fraction=1 / 5,
        agent_configs=_agent_configs(),
        profile_assignments=_profile_data(verified_profile_data),
    )
    try:
        env = build_environment(config, data_split="test", episode_provider=provider)
        learner = IPPOLearner(config, env)
        learner_state = learner.initialize(jax.random.PRNGKey(8))
        metadata = build_environment_metadata(env)
        artifact = learner.export_policy(learner_state, metadata)
        invalid_artifact = replace(
            artifact,
            policy_config=replace(
                artifact.policy_config,
                **{field: value},
            ),
        )
        with pytest.raises((TypeError, ValueError), match=field):
            IPPO_DEFINITION.load_policy(invalid_artifact, metadata)
    finally:
        provider.close()


def test_ippo_learner_runs_multiple_updates(verified_profile_data: Path):
    provider = _provider(verified_profile_data)
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=2,
        training_updates=3,
        ppo_epochs=1,
        num_minibatches=1,
        test_fraction=1 / 5,
        constraint_penalties={
            "soc_step": 1.5,
            "soc_end": 2.5,
            "temp_step": 3.5,
            "temp_end": 4.5,
            "substation": 5.5,
        },
        agent_configs=_agent_configs(),
        profile_assignments=_profile_data(verified_profile_data),
    )
    provider.set_split("train")
    env = build_environment(config, data_split="train", episode_provider=provider)
    trainer = IPPOLearner(config, env)
    assert trainer.metric_names[0] == "rollout_return_mean"
    np.testing.assert_allclose(
        np.asarray(
            trainer.constraint_schedule.fixed_penalties[
                : trainer.agent_constraint_count
            ]
        ),
        np.array([1.5, 2.5, 3.5, 4.5, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(
            trainer.constraint_schedule.fixed_penalties[
                trainer.agent_constraint_count :
            ]
        ),
            np.array([5.5], dtype=np.float32),
    )
    state = trainer.initialize(jax.random.PRNGKey(config.seed))
    iterator = iter(provider)
    metrics = []
    for _ in range(config.training_updates):
        state, update_metrics = trainer.update(state, next(iterator))
        metrics.append(update_metrics.metric_values)

    history = jnp.stack(metrics)
    assert history.shape == (3, len(trainer.metric_names))
    assert bool(jnp.all(jnp.isfinite(history)))
    clip_fraction = history[:, trainer.metric_names.index("clip_fraction")]
    assert bool(jnp.all((clip_fraction >= 0.0) & (clip_fraction <= 1.0)))
    assert bool(
        jnp.all(history[:, trainer.metric_names.index("policy_std_mean")] > 0.0)
    )
    assert int(state.update_count) == 3
    assert len(jax.tree_util.tree_leaves(state.params)) > 0
    provider.close()


def test_ippo_compact_batch_is_dynamic_across_jit_calls(
    verified_profile_data: Path,
):
    provider = _provider(verified_profile_data)
    config = TrainingConfig(
        algorithm=IPPO_DEFINITION,
        environment=HEMS,
        network_name="hems",
        num_parallel_envs=1,
        steps_per_environment_per_update=4,
        training_updates=1,
        ppo_epochs=1,
        num_minibatches=1,
        test_fraction=1 / 5,
        agent_configs=_agent_configs(),
        profile_assignments=_profile_data(verified_profile_data),
    )
    provider.set_split("train")
    env = build_environment(config, data_split="train", episode_provider=provider)
    trainer = IPPOLearner(config, env)
    state = trainer.initialize(jax.random.PRNGKey(config.seed))
    batch_a = next(iter(provider))
    batch_b = jax.tree.map(lambda values: values, batch_a)
    batch_b["demand"]["demand"] = (
        batch_b["demand"]["demand"] + jnp.float32(2.0)
    )

    rollout_key = jax.random.PRNGKey(123)
    state_a = jax.jit(trainer._initialize_rollout_state)(rollout_key, batch_a)
    state_b = jax.jit(trainer._initialize_rollout_state)(rollout_key, batch_b)
    assert not any(
        name.endswith("_ts") for name in state_a.env_state.__dataclass_fields__
    )

    collect = jax.jit(trainer._collect_trajectories)
    _, traj_a, _ = collect(
        state.params,
        state_a,
        batch_a,
        trainer.constraint_schedule.fixed_penalties,
    )
    _, traj_b, _ = collect(
        state.params,
        state_b,
        batch_b,
        trainer.constraint_schedule.fixed_penalties,
    )
    assert not np.allclose(
        np.asarray(traj_a.info["cost"]),
        np.asarray(traj_b.info["cost"]),
    )


def test_ippo_episode_provider_samples_with_replacement_for_large_batches(
    verified_profile_data: Path,
):
    provider = _provider(verified_profile_data)
    provider.num_parallel_envs = 999

    batch = next(iter(provider))

    assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
    assert batch["agent"]["import_price"].shape == (999, 1, 96)
    assert batch["demand"]["demand"].shape == (999, 1, 96)
    assert batch["solar"]["solar"].shape == (999, 1, 96)
    assert batch["heat_pump"]["outdoor_temp"].shape == (999, 1, 96)
