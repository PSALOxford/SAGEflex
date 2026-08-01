from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from sageflex.algorithms.api import build_env_metadata
from sageflex.algorithms.primal_dual_marl import (
    ALGORITHM_NAME,
    MARLPolicy,
    PRIMAL_DUAL_ENTRY,
    POLICY_VARIANTS,
    PrimalDualLearner,
    PrimalDualLearnerState,
    PrimalDualPolicyConfig,
    TrainingConfig,
    build_type_signature_one_hot,
    get_active_constraint_weights,
    make_critic_obs,
    sample_categorical,
)
from sageflex.algorithms.util import slice_episode_step, stack_agent_obs
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs import make_env
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.types import ConstraintValues, StepCosts, TimeStep


EXAMPLE_DEVICE_DATA = Path("src/sageflex/data/envs/example_device_data")


def _agent_configs() -> list[dict]:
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


def _profile_data() -> dict:
    return {
        "path": EXAMPLE_DEVICE_DATA,
        "shared": {
            "agent": False,
            "demand": False,
            "solar": False,
            "heat_pump": False,
        },
    }


def _provider(episode_length: int = 4) -> GrainEpisodeProvider:
    agent_configs = _agent_configs()
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_data=_profile_data(),
        episode_length=episode_length,
        episodes_per_batch=1,
    )


def _provider_for(config: TrainingConfig) -> GrainEpisodeProvider:
    return GrainEpisodeProvider(
        agent_configs=config.agent_configs,
        profile_requirements=build_profile_requirements(config.agent_configs),
        profile_data=config.profile_data,
        episode_length=config.episode_length,
        episodes_per_batch=config.episodes_per_batch,
    )


def _training_config(
    *,
    constraint_mode: str = "dual",
    primal_steps_per_dual: int = 2,
) -> TrainingConfig:
    return TrainingConfig(
        algorithm=ALGORITHM_NAME,
        policy_variant="ippo",
        constraint_mode=constraint_mode,
        env_name="hems",
        network_name="hems",
        num_agents=1,
        num_dual_iterations=2,
        primal_steps_per_dual=primal_steps_per_dual,
        ppo_epochs=1,
        num_minibatches=1,
        episodes_per_batch=1,
        episode_length=4,
        env_kwargs={"hours": 1, "dt": 0.25},
        test_prop=0.2,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        constraint_coeffs={
            "soc_step": 1.5,
            "soc_end": 2.5,
            "temp_step": 3.5,
            "temp_end": 4.5,
            "gen_ramp": 0.0,
            "substation": 5.5,
        },
        constraint_lrs={
            "soc_step": 2.0,
            "soc_end": 0.0,
            "temp_step": 0.0,
            "temp_end": 0.0,
            "gen_ramp": 0.0,
            "substation": 4.0,
        },
    )


def _single_action_config(
    policy_variant: str,
    action_type: str,
) -> TrainingConfig:
    base_agent = _agent_configs()[0]
    agent_configs = [
        {
            **base_agent,
            "devices": [
                device
                for device in base_agent["devices"]
                if device["type"] != "heat_pump"
            ],
        }
    ]
    profile_data = {
        "path": EXAMPLE_DEVICE_DATA,
        "shared": {"agent": False, "demand": False, "solar": False},
    }
    return replace(
        _training_config(),
        policy_variant=policy_variant,
        action_type=action_type,
        agent_configs=agent_configs,
        profile_data=profile_data,
    )


@pytest.fixture(scope="module")
def dual_provider() -> GrainEpisodeProvider:
    provider = _provider()
    yield provider
    provider.close()


@pytest.fixture(scope="module")
def dual_learner(dual_provider: GrainEpisodeProvider) -> PrimalDualLearner:
    config = _training_config()
    env = make_env(config, mode="train", episode_provider=dual_provider)
    return PrimalDualLearner(config, env)


def _first_time_step(provider: GrainEpisodeProvider, env):
    episode_batch = next(iter(provider))
    first_episode_step = jax.tree.map(
        lambda values: values[0],
        slice_episode_step(episode_batch, 0),
    )
    _, time_step = env.reset(
        jax.random.PRNGKey(10),
        episode_step=first_episode_step,
    )
    return episode_batch, time_step


def test_constraint_weights_follow_the_declared_mode() -> None:
    fixed = TrainingConfig(
        constraint_mode="fixed",
        constraint_coeffs={"soc_step": 3.0},
        constraint_lrs={"soc_step": 99.0},
    )
    dual = TrainingConfig(
        constraint_mode="dual",
        constraint_coeffs={"soc_step": 99.0},
        constraint_lrs={"soc_step": 3.0},
    )
    assert get_active_constraint_weights(fixed) == {"soc_step": 3.0}
    assert get_active_constraint_weights(dual) == {"soc_step": 3.0}


def test_policy_variants_build_their_exact_critic_inputs() -> None:
    local = jnp.ones((3, 4), dtype=jnp.float32)
    global_observation = jnp.arange(7, dtype=jnp.float32)
    type_one_hot = jnp.eye(3, 2, dtype=jnp.float32)

    np.testing.assert_array_equal(
        make_critic_obs(local, global_observation, "ippo", type_one_hot),
        local,
    )
    np.testing.assert_array_equal(
        make_critic_obs(local, global_observation, "mappo_homo", type_one_hot),
        global_observation,
    )
    heterogeneous = make_critic_obs(
        local,
        global_observation,
        "mappo_het",
        type_one_hot,
    )
    assert heterogeneous.shape == (3, 13)
    np.testing.assert_array_equal(
        heterogeneous[:, :7],
        jnp.broadcast_to(global_observation, (3, 7)),
    )


@pytest.mark.parametrize("policy_variant", POLICY_VARIANTS)
@pytest.mark.parametrize("action_type", ("continuous", "discrete"))
@pytest.mark.parametrize("batch_shape", ((), (2,)))
def test_policy_variants_preserve_output_shapes(
    policy_variant: str,
    action_type: str,
    batch_shape: tuple[int, ...],
) -> None:
    num_agents, obs_dim, global_dim, num_types = 3, 4, 7, 2
    local = jnp.ones(
        (num_agents, *batch_shape, obs_dim),
        dtype=jnp.float32,
    )
    global_observation = jnp.ones(
        (*batch_shape, global_dim),
        dtype=jnp.float32,
    )
    type_one_hot = jnp.eye(num_agents, num_types, dtype=jnp.float32)
    critic = make_critic_obs(
        local,
        global_observation,
        policy_variant,
        type_one_hot,
    )
    action_dim = 5 if action_type == "discrete" else 2
    model = MARLPolicy(
        num_agents=num_agents,
        action_dim=action_dim,
        action_type=action_type,
        policy_variant=policy_variant,
    )
    params = model.init(jax.random.PRNGKey(3), local, critic)
    output = jax.jit(model.apply)(params, local, critic)

    assert output[0].shape == (num_agents, *batch_shape, action_dim)
    assert output[1].shape == (num_agents, *batch_shape)
    if action_type == "continuous":
        assert output[2].shape == (num_agents, action_dim)


@pytest.mark.parametrize("policy_variant", POLICY_VARIANTS)
@pytest.mark.parametrize("action_type", ("continuous", "discrete"))
@pytest.mark.parametrize("deterministic", (True, False))
def test_inference_policy_accepts_batched_time_steps(
    policy_variant: str,
    action_type: str,
    deterministic: bool,
) -> None:
    config = _single_action_config(policy_variant, action_type)
    provider = _provider_for(config)
    try:
        env = make_env(config, mode="test", episode_provider=provider)
        learner = PrimalDualLearner(config, env)
        policy = learner.make_policy(learner.init(jax.random.PRNGKey(4)))
        _, time_step = _first_time_step(provider, env)
        batched_time_step = jax.tree.map(
            lambda value: jnp.stack((value, value)),
            time_step,
        )

        actions, _, info = policy.act(
            (),
            batched_time_step,
            jax.random.PRNGKey(5),
            deterministic=deterministic,
        )

        assert actions[env.agents[0]].shape == (2, 1)
        assert info.values.shape == (1, 2, 2)
        assert info.values.dtype == jnp.float32
    finally:
        provider.close()


def test_type_signature_encoding_is_stable_and_float32() -> None:
    one_hot, order = build_type_signature_one_hot(
        ("battery", "heat_pump", "battery")
    )
    assert order == ("battery", "heat_pump")
    assert one_hot.dtype == jnp.float32
    np.testing.assert_array_equal(
        one_hot,
        np.asarray([[1, 0], [0, 1], [1, 0]], dtype=np.float32),
    )


def test_categorical_sampling_stays_int32_with_x64_enabled() -> None:
    with jax.enable_x64(True):
        action, log_prob = sample_categorical(
            jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float32),
            jax.random.PRNGKey(8),
        )
    assert action.dtype == jnp.int32
    assert log_prob.dtype == jnp.float32


def test_learner_init_contains_only_algorithm_state(
    dual_learner: PrimalDualLearner,
) -> None:
    state = dual_learner.init(jax.random.PRNGKey(0))
    assert isinstance(state, PrimalDualLearnerState)
    assert state.lambdas.shape == (dual_learner.n_constraints,)
    assert state.lambdas.dtype == jnp.float32
    assert state.rng.shape == (2,)
    assert state.update_count.dtype == jnp.int32
    assert not hasattr(state, "episode_provider")


def test_projected_dual_update_and_fixed_penalties() -> None:
    dual_config = _training_config()
    dual_provider = _provider_for(dual_config)
    dual = PrimalDualLearner(
        dual_config,
        make_env(
            dual_config,
            mode="train",
            episode_provider=dual_provider,
        ),
    )
    dual_state = dual.init(jax.random.PRNGKey(1))
    updated = dual._dual_update_step(
        dual_state.lambdas,
        jnp.asarray(
            [3.0, 10.0, 10.0, 10.0, 10.0, 0.5, 1.0],
            dtype=jnp.float32,
        ),
    )
    np.testing.assert_array_equal(
        updated,
        np.asarray([6.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float32),
    )

    fixed_config = _training_config(constraint_mode="fixed")
    fixed_provider = _provider_for(fixed_config)
    fixed = PrimalDualLearner(
        fixed_config,
        make_env(
            fixed_config,
            mode="train",
            episode_provider=fixed_provider,
        ),
    )
    fixed_state = fixed.init(jax.random.PRNGKey(2))
    np.testing.assert_array_equal(
        fixed._dual_update_step(
            fixed_state.lambdas,
            jnp.ones((fixed.n_constraints,), dtype=jnp.float32),
        ),
        fixed_state.lambdas,
    )
    dual_provider.close()
    fixed_provider.close()


def test_learn_chunk_is_jitted_and_uses_caller_owned_batches(
    dual_learner: PrimalDualLearner,
    dual_provider: GrainEpisodeProvider,
) -> None:
    dual_provider.set_split("train")
    state = dual_learner.init(jax.random.PRNGKey(4))
    state, metrics = dual_learner.learn_chunk(
        state, next(iter(dual_provider))
    )
    jax.block_until_ready((state, metrics))

    assert int(state.update_count) == 1
    assert metrics.values.shape == (len(dual_learner.metric_names),)
    assert metrics.values.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(metrics.values)))
    np.testing.assert_array_equal(
        state.lambdas,
        np.zeros((dual_learner.n_constraints,), dtype=np.float32),
    )

    state, metrics = dual_learner.learn_chunk(state, next(dual_provider))
    jax.block_until_ready((state, metrics))
    assert int(state.update_count) == 2
    assert bool(jnp.all(jnp.isfinite(state.lambdas)))


def test_policy_artifact_round_trip_reproduces_deterministic_actions() -> None:
    config = _training_config()
    provider = _provider_for(config)
    try:
        env = make_env(config, mode="test", episode_provider=provider)
        learner = PrimalDualLearner(config, env)
        state = learner.init(jax.random.PRNGKey(21))
        _, time_step = _first_time_step(provider, env)
        expected_policy = learner.make_policy(state)
        expected_actions, _, expected_info = expected_policy.act(
            (),
            time_step,
            jax.random.PRNGKey(22),
            deterministic=True,
        )

        metadata = build_env_metadata(env)
        artifact = learner.export_policy(state, metadata)
        restored_policy = PRIMAL_DUAL_ENTRY.load_policy(artifact, metadata)
        restored_actions, _, restored_info = restored_policy.act(
            (),
            time_step,
            jax.random.PRNGKey(999),
            deterministic=True,
        )

        assert isinstance(artifact.policy_config, PrimalDualPolicyConfig)
        for name in env.agents:
            np.testing.assert_array_equal(
                restored_actions[name], expected_actions[name]
            )
        np.testing.assert_array_equal(restored_info.values, expected_info.values)
    finally:
        provider.close()


@pytest.mark.parametrize(
    "field, value, expected_error",
    (
        ("init_log_std", np.nan, "init_log_std"),
        ("init_log_std", 1.0 + 2.0j, "init_log_std"),
        ("agent_type_signatures", "battery", "agent_type_signatures"),
        ("agent_type_signatures", (1,), "agent_type_signatures"),
        ("agent_type_signatures", ("",), "agent_type_signatures"),
    ),
)
def test_policy_artifact_rejects_invalid_static_fields(
    field: str,
    value,
    expected_error: str,
) -> None:
    config = _training_config()
    provider = _provider_for(config)
    try:
        env = make_env(config, mode="test", episode_provider=provider)
        learner = PrimalDualLearner(config, env)
        learner_state = learner.init(jax.random.PRNGKey(23))
        metadata = build_env_metadata(env)
        artifact = learner.export_policy(learner_state, metadata)
        invalid_artifact = replace(
            artifact,
            policy_config=replace(artifact.policy_config, **{field: value}),
        )

        with pytest.raises((TypeError, ValueError), match=expected_error):
            PRIMAL_DUAL_ENTRY.load_policy(invalid_artifact, metadata)
    finally:
        provider.close()


@pytest.mark.parametrize("value", (True, np.nan, 1.0 + 2.0j))
def test_learner_rejects_invalid_initial_log_standard_deviation(value) -> None:
    config = replace(_training_config(), init_log_std=value)
    provider = _provider_for(config)
    try:
        env = make_env(config, mode="train", episode_provider=provider)
        with pytest.raises((TypeError, ValueError), match="init_log_std"):
            PrimalDualLearner(config, env)
    finally:
        provider.close()


def test_algorithm_entry_builds_the_complete_public_learner() -> None:
    config = _training_config()
    provider = _provider_for(config)
    env = make_env(config, mode="train", episode_provider=provider)
    learner = PRIMAL_DUAL_ENTRY.build(config, env)

    assert learner.num_updates == 4
    assert learner.metric_names[:5] == (
        "cost",
        "actor_loss",
        "critic_loss",
        "entropy",
        "ratio",
    )
    provider.close()


def test_primal_dual_full_rollout_keeps_exact_batch_shapes(
    dual_learner: PrimalDualLearner,
    dual_provider: GrainEpisodeProvider,
) -> None:
    dual_provider.set_split("train")
    episode_batch = next(iter(dual_provider))
    state = dual_learner.init(jax.random.PRNGKey(30))
    rollout = dual_learner._collect_batch(
        state.params,
        jax.random.PRNGKey(31),
        state.lambdas,
        episode_batch,
    )
    local, global_observations, _, _, _, _, discounts, valid, _, metrics = rollout

    assert local.shape[:3] == (1, 4, dual_learner.num_agents)
    assert global_observations.shape == (1, 4, dual_learner.global_obs_dim)
    assert discounts.shape == (1, 4)
    assert valid.shape == (1, 4)
    assert metrics["all_vio"].shape == (1, 4, dual_learner.n_constraints)
    assert bool(np.asarray(valid)[0, -1])
    assert float(np.asarray(discounts)[0, -1]) == 0.0


def test_gae_terminal_transition_does_not_bootstrap(
    dual_learner: PrimalDualLearner,
) -> None:
    rewards = jnp.asarray([[2.0]], dtype=jnp.float32)
    values = jnp.asarray([[1.0]], dtype=jnp.float32)
    advantages, targets = dual_learner._compute_gae(
        rewards,
        values,
        jnp.asarray([0.0], dtype=jnp.float32),
        jnp.asarray([True]),
        jnp.asarray([jnp.nan], dtype=jnp.float32),
    )
    np.testing.assert_allclose(advantages, [[1.0]], rtol=1e-5)
    np.testing.assert_allclose(targets, [[2.0]], rtol=1e-5)


@struct.dataclass
class _EarlyStopState:
    step_count: jax.Array  # int32 scalar
    stop_after: jax.Array  # int32 scalar


def _inapplicable_constraints(value: jax.Array) -> ConstraintValues:
    agent = {"local": (100.0 * value)[None]}
    global_values = {"global": 1000.0 * value}
    return ConstraintValues(
        normalised_agent_violations=agent,
        raw_agent_violations=agent,
        normalised_global_violations=global_values,
        raw_global_violations=global_values,
        normalised_agent_margins=agent,
        raw_agent_margins=agent,
        normalised_global_margins=global_values,
        raw_global_margins=global_values,
        agent_applicability={"local": jnp.zeros((1,), dtype=jnp.bool_)},
        global_applicability={"global": jnp.asarray(False, dtype=jnp.bool_)},
    )


def _early_stop_time_step(
    step_count: jax.Array | int,
    *,
    first: bool = False,
    terminated: jax.Array | bool = False,
) -> TimeStep:
    count = jnp.asarray(step_count, dtype=jnp.float32)
    terminated = jnp.asarray(terminated, dtype=jnp.bool_)
    observation = jnp.where(terminated, jnp.nan, count)
    return TimeStep(
        observations={"agent": observation[None]},
        global_observation=(observation + 10.0)[None],
        rewards={"agent": count},
        first=jnp.asarray(first, dtype=jnp.bool_),
        terminated=terminated,
        truncated=jnp.asarray(False, dtype=jnp.bool_),
        discount=jnp.where(terminated, 0.0, 1.0).astype(jnp.float32),
        costs=StepCosts(
            normalised_agent=count[None],
            original_agent=count[None],
            normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
            original_global_extra=jnp.asarray(7.0, dtype=jnp.float32),
        ),
        constraints=_inapplicable_constraints(count),
    )


class _EarlyStopEnv:
    def reset(self, key, episode_step):
        del key
        state = _EarlyStopState(
            step_count=jnp.asarray(0, dtype=jnp.int32),
            stop_after=episode_step["stop_after"],
        )
        return state, _early_stop_time_step(0, first=True)

    def step(self, key, state, actions, next_episode_step):
        del key, actions, next_episode_step
        next_count = state.step_count + jnp.asarray(1, dtype=jnp.int32)
        terminated = next_count >= state.stop_after
        return state.replace(step_count=next_count), _early_stop_time_step(
            next_count,
            terminated=terminated,
        )


class _ScalarMARLPolicy:
    def apply(self, params, local_observations, critic_observations):
        del params, critic_observations
        action_means = jnp.zeros(
            local_observations.shape[:-1] + (1,),
            dtype=jnp.float32,
        )
        values = local_observations[..., 0]
        return action_means, values, jnp.zeros_like(action_means)


def test_early_termination_zeroes_fixed_shape_filler_rows() -> None:
    learner = object.__new__(PrimalDualLearner)
    learner.config = SimpleNamespace(
        action_type="continuous",
        episodes_per_batch=2,
        gamma=0.99,
        gae_lambda=0.95,
    )
    learner.action_type = "continuous"
    learner.env = _EarlyStopEnv()
    learner.model = _ScalarMARLPolicy()
    learner.num_agents = 1
    learner.agent_names = ("agent",)
    learner.episode_length = 4
    learner.policy_variant = "ippo"
    learner.device_type_one_hot = jnp.ones((1, 1), dtype=jnp.float32)
    learner.agent_constraint_names = ("local",)
    learner.global_constraint_names = ("global",)
    learner.n_agent_constraints = 1

    rollout = learner._collect_batch(
        params=jnp.zeros((1,), dtype=jnp.float32),
        rng_key=jax.random.PRNGKey(0),
        lambdas=jnp.ones((2,), dtype=jnp.float32),
        episode_batch={
            "stop_after": jnp.asarray(
                [[1, 1, 1, 1], [3, 3, 3, 3]],
                dtype=jnp.int32,
            )
        },
    )
    rewards, discounts, valid, metrics = rollout[4], rollout[6], rollout[7], rollout[9]

    np.testing.assert_array_equal(
        valid,
        np.asarray(
            [[True, False, False, False], [True, True, True, False]],
            dtype=np.bool_,
        ),
    )
    np.testing.assert_array_equal(
        rewards[..., 0],
        np.asarray(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        discounts,
        np.asarray(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        metrics["all_vio"],
        np.zeros((2, 4, 2), dtype=np.float32),
    )


def test_ppo_metrics_ignore_early_termination_fillers(
    dual_learner: PrimalDualLearner,
) -> None:
    learner = dual_learner
    state = learner.init(jax.random.PRNGKey(10))
    num_agents = learner.num_agents
    obs_dim = learner.metadata.observation_specs[0].shape[0]
    global_dim = learner.global_obs_dim
    action_dim = learner.metadata.action_specs[0].shape[0]

    def run_update(num_rows: int, valid: jax.Array):
        # float32 (N, A, O), float32 (N, S), and float32 (N, A, U).
        local_obs = jnp.zeros(
            (num_rows, num_agents, obs_dim),
            dtype=jnp.float32,
        )
        global_obs = jnp.zeros((num_rows, global_dim), dtype=jnp.float32)
        actions = jnp.zeros(
            (num_rows, num_agents, action_dim),
            dtype=jnp.float32,
        )
        agent_values = jnp.arange(
            num_rows * num_agents,
            dtype=jnp.float32,
        ).reshape(num_rows, num_agents)
        return learner._ppo_update_epochs(
            state.params,
            state.opt_state,
            jax.random.PRNGKey(11),
            local_obs,
            global_obs,
            actions,
            jnp.zeros((num_rows, num_agents), dtype=jnp.float32),
            agent_values + 1.0,
            agent_values + 0.5,
            agent_values,
            valid,
        )

    base = run_update(2, jnp.asarray([True, True]))
    padded = run_update(4, jnp.asarray([True, True, False, False]))

    for padded_metric, base_metric in zip(padded[2:], base[2:], strict=True):
        np.testing.assert_allclose(padded_metric, base_metric, rtol=1e-5, atol=1e-6)


def test_all_invalid_minibatch_preserves_adam_state_after_valid_update(
    dual_learner: PrimalDualLearner,
) -> None:
    learner = dual_learner
    state = learner.init(jax.random.PRNGKey(20))
    num_rows = 2
    # float32 (N, A, O), float32 (N, S), and float32 (N, A, U).
    local_obs = jnp.ones(
        (
            num_rows,
            learner.num_agents,
            learner.metadata.observation_specs[0].shape[0],
        ),
        dtype=jnp.float32,
    )
    global_obs = jnp.ones(
        (num_rows, learner.global_obs_dim),
        dtype=jnp.float32,
    )
    actions = jnp.zeros(
        (
            num_rows,
            learner.num_agents,
            learner.metadata.action_specs[0].shape[0],
        ),
        dtype=jnp.float32,
    )
    old_log_probs = jnp.zeros(
        (num_rows, learner.num_agents),
        dtype=jnp.float32,
    )
    advantages = jnp.arange(
        1,
        num_rows * learner.num_agents + 1,
        dtype=jnp.float32,
    ).reshape(num_rows, learner.num_agents)
    targets = jnp.ones(
        (num_rows, learner.num_agents),
        dtype=jnp.float32,
    )
    old_values = jnp.zeros_like(targets)

    valid_result = learner._ppo_update_epochs(
        state.params,
        state.opt_state,
        jax.random.PRNGKey(21),
        local_obs,
        global_obs,
        actions,
        old_log_probs,
        advantages,
        targets,
        old_values,
        jnp.ones((num_rows,), dtype=jnp.bool_),
    )
    updated_params, updated_opt_state = valid_result[:2]
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(
            jax.tree.leaves(state.params),
            jax.tree.leaves(updated_params),
            strict=True,
        )
    )

    # Adam would apply stored momentum even with zero gradients, so the invalid
    # branch must skip the optimiser call rather than feed it zero gradients.
    zero_grads = jax.tree.map(jnp.zeros_like, updated_params)
    momentum_updates, _ = learner.tx.update(
        zero_grads,
        updated_opt_state,
        updated_params,
    )
    momentum_params = optax.apply_updates(updated_params, momentum_updates)
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(
            jax.tree.leaves(updated_params),
            jax.tree.leaves(momentum_params),
            strict=True,
        )
    )

    invalid_result = learner._ppo_update_epochs(
        updated_params,
        updated_opt_state,
        jax.random.PRNGKey(22),
        local_obs,
        global_obs,
        actions,
        old_log_probs,
        100.0 * advantages,
        100.0 * targets,
        old_values,
        jnp.zeros((num_rows,), dtype=jnp.bool_),
    )
    final_params, final_opt_state = invalid_result[:2]

    for final_leaf, updated_leaf in zip(
        jax.tree.leaves(final_params),
        jax.tree.leaves(updated_params),
        strict=True,
    ):
        np.testing.assert_array_equal(final_leaf, updated_leaf)
    for final_leaf, updated_leaf in zip(
        jax.tree.leaves(final_opt_state),
        jax.tree.leaves(updated_opt_state),
        strict=True,
    ):
        np.testing.assert_array_equal(final_leaf, updated_leaf)
    for metric in invalid_result[2:]:
        assert float(metric) == 0.0
