from pathlib import Path
from types import SimpleNamespace

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from sageflex.algorithms.primal_dual_marl import (
    MARLPolicy,
    MARLTrainer,
    TrainingConfig,
    build_type_signature_one_hot,
    get_active_constraint_weights,
    make_critic_obs,
    normalize_policy_variant,
    sample_categorical,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.types import ConstraintValues, StepCosts, TimeStep
from sageflex.experiments.evaluation import (
    _build_primal_policy,
    _greedy_discrete_actions,
)
from sageflex.jaxmarl_util.spaces import Box
from sageflex.utils.artifacts import load_model, save_model


EXAMPLE_DEVICE_DATA = Path("src/sageflex/data/envs/example_device_data")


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


def _early_stop_time_step(step_count, *, first=False, terminated=False) -> TimeStep:
    count = jnp.asarray(step_count, dtype=jnp.float32)
    terminated = jnp.asarray(terminated, dtype=jnp.bool_)
    local_observation = jnp.where(terminated, jnp.nan, count)
    global_observation = jnp.where(terminated, jnp.nan, count + 10.0)
    return TimeStep(
        observations={"agent": local_observation[None]},
        global_observation=global_observation[None],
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
        next_state = state.replace(step_count=next_count)
        return next_state, _early_stop_time_step(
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


@pytest.fixture(scope="module")
def minimal_dual_trainer():
    """Minimal dual-mode HEMS trainer shared across tests that need a MARLTrainer."""
    config = TrainingConfig(
        algorithm="primal_dual_marl",
        policy_variant="ippo",
        constraint_mode="dual",
        env_name="hems",
        network_name="hems",
        num_dual_iterations=1,
        primal_steps_per_dual=1,
        ppo_epochs=1,
        episodes_per_batch=1,
        episode_length=96,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
        constraint_lrs={
            "soc_step": 1.0,
            "soc_end": 1.0,
            "temp_step": 1.0,
            "temp_end": 1.0,
            "gen_ramp": 1.0,
            "substation": 1.0,
        },
    )
    return MARLTrainer(config)


def _provider(episode_length: int = 96) -> GrainEpisodeProvider:
    agent_configs = _agent_configs()
    return GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(agent_configs),
        profile_data=_profile_data(),
        episode_length=episode_length,
        episodes_per_batch=1,
    )


def test_get_active_constraint_weights_uses_fixed_coeffs_for_fixed_mode():
    config = TrainingConfig(
        constraint_mode="fixed",
        constraint_coeffs={"soc_step": 3.0, "substation": 7.0},
        constraint_lrs={"soc_step": 99.0},
    )
    assert get_active_constraint_weights(config) == {"soc_step": 3.0, "substation": 7.0}


def test_fixed_constraint_mode_keeps_penalties_constant():
    config = TrainingConfig(
        algorithm="primal_dual_marl",
        policy_variant="ippo",
        constraint_mode="fixed",
        env_name="hems",
        network_name="hems",
        num_dual_iterations=1,
        primal_steps_per_dual=1,
        ppo_epochs=1,
        episodes_per_batch=1,
        episode_length=96,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
        constraint_coeffs={
            "soc_step": 1.5,
            "soc_end": 2.5,
            "temp_step": 3.5,
            "temp_end": 4.5,
            "gen_ramp": 0.0,
            "substation": 5.5,
        },
    )
    trainer = MARLTrainer(config)

    expected = np.array(
        [1.5, 2.5, 3.5, 4.5, 0.0, 5.5, 0.0], dtype=np.float32
    )
    np.testing.assert_allclose(np.asarray(trainer.dual_state["lambdas"]), expected)

    updated = trainer._dual_update_step(
        trainer.dual_state,
        jnp.ones(trainer.n_constraints, dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        np.asarray(updated["lambdas"]),
        expected,
    )


def test_dual_constraint_mode_updates_lambdas():
    config = TrainingConfig(
        algorithm="primal_dual_marl",
        policy_variant="ippo",
        constraint_mode="dual",
        env_name="hems",
        network_name="hems",
        num_dual_iterations=1,
        primal_steps_per_dual=1,
        ppo_epochs=1,
        episodes_per_batch=1,
        episode_length=96,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_provider=_provider(),
        constraint_lrs={
            "soc_step": 2.0,
            "soc_end": 0.0,
            "temp_step": 0.0,
            "temp_end": 0.0,
            "gen_ramp": 0.0,
            "substation": 4.0,
        },
    )
    trainer = MARLTrainer(config)

    updated = trainer._dual_update_step(
        trainer.dual_state,
        jnp.array(
            [3.0, 10.0, 10.0, 10.0, 10.0, 0.5, 1.0],
            dtype=jnp.float32,
        ),
    )
    np.testing.assert_allclose(
        np.asarray(updated["lambdas"]),
        np.array([6.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float32),
    )


def test_primal_dual_episode_provider_samples_with_replacement_for_large_batches():
    provider = _provider()
    provider.episodes_per_batch = 999

    batch = next(iter(provider))

    assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
    assert batch["agent"]["export_price"].shape == (999, 1, 96)
    assert batch["demand"]["demand"].shape == (999, 1, 96)
    assert batch["solar"]["solar"].shape == (999, 1, 96)
    assert batch["heat_pump"]["outdoor_temp"].shape == (999, 1, 96)


def test_primal_dual_full_episode_accepts_compact_vmap_batch(
    minimal_dual_trainer,
):
    trainer = minimal_dual_trainer
    episode_batch = trainer._next_episode_batch()

    rollout = trainer._collect_batch_jit(
        trainer.params,
        jax.random.PRNGKey(17),
        trainer.dual_state,
        episode_batch,
    )

    (
        local_obs,
        global_obs,
        _,
        _,
        _,
        _,
        discounts,
        valid,
        _,
        _,
    ) = rollout
    assert local_obs.shape[:2] == (1, trainer.episode_length)
    assert global_obs.shape == (
        1,
        trainer.episode_length,
        trainer.global_obs_dim,
    )
    assert discounts.shape == (1, trainer.episode_length)
    assert valid.shape == (1, trainer.episode_length)
    assert bool(np.asarray(valid)[0, -1])
    assert float(np.asarray(discounts)[0, -1]) == 0.0


def test_primal_dual_rollout_masks_early_termination_fillers():
    trainer = object.__new__(MARLTrainer)
    trainer.config = SimpleNamespace(
        action_type="continuous",
        episodes_per_batch=2,
        gamma=0.99,
        gae_lambda=0.95,
    )
    trainer.action_type = "continuous"
    trainer.env = _EarlyStopEnv()
    trainer.model = _ScalarMARLPolicy()
    trainer.num_agents = 1
    trainer.agent_names = ("agent",)
    trainer.episode_length = 4
    trainer.policy_variant = "ippo"
    trainer.device_type_one_hot = jnp.ones((1, 1), dtype=jnp.float32)
    trainer.agent_constraint_names = ("local",)
    trainer.global_constraint_names = ("global",)
    trainer.n_agent_constraints = 1
    trainer.constraint_mode = "dual"
    trainer.lrs = jnp.ones((2,), dtype=jnp.float32)

    episode_batch = {
        "stop_after": jnp.asarray(
            [[1, 1, 1, 1], [3, 3, 3, 3]],
            dtype=jnp.int32,
        )
    }
    rollout = trainer._collect_batch(
        params=jnp.zeros((1,), dtype=jnp.float32),
        rng_key=jax.random.PRNGKey(0),
        dual_state={"lambdas": jnp.ones((2,), dtype=jnp.float32)},
        episode_batch=episode_batch,
    )
    (
        local_obs,
        global_obs,
        actions,
        log_probs,
        rewards,
        values,
        discounts,
        valid,
        final_values,
        step_metrics,
    ) = rollout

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
        step_metrics["total_cost_GBP"],
        np.asarray(
            [[8.0, 0.0, 0.0, 0.0], [8.0, 9.0, 10.0, 0.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        step_metrics["all_vio"],
        np.zeros((2, 4, 2), dtype=np.float32),
    )
    mean_violations = jnp.mean(
        jnp.sum(step_metrics["all_vio"], axis=1), axis=0
    )
    updated_dual = trainer._dual_update_step(
        {"lambdas": jnp.ones((2,), dtype=jnp.float32)},
        mean_violations,
    )
    np.testing.assert_array_equal(updated_dual["lambdas"], [1.0, 1.0])
    np.testing.assert_array_equal(local_obs[0, :, 0, 0], [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(local_obs[1, :, 0, 0], [0.0, 1.0, 2.0, 0.0])
    np.testing.assert_array_equal(global_obs[0, :, 0], [10.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(global_obs[1, :, 0], [10.0, 11.0, 12.0, 0.0])
    np.testing.assert_array_equal(final_values, np.zeros((2, 1), dtype=np.float32))
    invalid = ~valid
    np.testing.assert_array_equal(
        jnp.where(invalid[..., None, None], actions, 0.0),
        jnp.zeros_like(actions),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid[..., None], log_probs, 0.0),
        jnp.zeros_like(log_probs),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid[..., None], values, 0.0),
        jnp.zeros_like(values),
    )
    advantages, targets = trainer._batch_gae(
        rewards,
        values,
        discounts,
        valid,
        final_values,
    )
    assert bool(jnp.all(jnp.isfinite(advantages)))
    assert bool(jnp.all(jnp.isfinite(targets)))
    np.testing.assert_array_equal(
        jnp.where(invalid[..., None], advantages, 0.0),
        jnp.zeros_like(advantages),
    )
    np.testing.assert_array_equal(
        jnp.where(invalid[..., None], targets, 0.0),
        jnp.zeros_like(targets),
    )


# ==============================================================================
# normalize_policy_variant
# ==============================================================================


def test_normalize_policy_variant_accepts_all_valid_variants():
    for v in ("ippo", "mappo_homo", "mappo_het"):
        assert normalize_policy_variant(v) == v


def test_normalize_policy_variant_strips_whitespace_and_lowercases():
    assert normalize_policy_variant(" MAPPO_HET ") == "mappo_het"


def test_normalize_policy_variant_invalid_raises():
    with pytest.raises(ValueError, match="Unsupported policy_variant"):
        normalize_policy_variant("unknown")


# ==============================================================================
# make_critic_obs
# ==============================================================================


def test_make_critic_obs_ippo_returns_obs_unchanged():
    obs = jnp.ones((3, 4))
    global_obs = jnp.arange(7, dtype=jnp.float32)
    result = make_critic_obs(obs, global_obs, "ippo")
    np.testing.assert_array_equal(result, obs)


def test_make_critic_obs_mappo_homo_uses_single_global_vector():
    obs = jnp.ones((3, 4))
    global_obs = jnp.arange(7, dtype=jnp.float32)
    result = make_critic_obs(obs, global_obs, "mappo_homo")
    np.testing.assert_array_equal(result, global_obs)


def test_make_critic_obs_mappo_het_shape_with_one_hot():
    num_agents, obs_dim, global_dim, num_types = 3, 4, 7, 2
    obs = jnp.ones((num_agents, obs_dim))
    global_obs = jnp.arange(global_dim, dtype=jnp.float32)
    one_hot = jnp.eye(num_agents, num_types)
    result = make_critic_obs(obs, global_obs, "mappo_het", one_hot)
    assert result.shape == (num_agents, global_dim + obs_dim + num_types)
    np.testing.assert_array_equal(
        result[:, :global_dim],
        jnp.broadcast_to(global_obs, (num_agents, global_dim)),
    )


def test_make_critic_obs_mappo_het_shape_without_one_hot():
    num_agents, obs_dim, global_dim = 3, 4, 7
    obs = jnp.ones((num_agents, obs_dim))
    global_obs = jnp.arange(global_dim, dtype=jnp.float32)
    result = make_critic_obs(obs, global_obs, "mappo_het")
    assert result.shape == (num_agents, global_dim + obs_dim)


def test_make_critic_obs_invalid_variant_raises():
    with pytest.raises(ValueError, match="Unsupported policy_variant"):
        make_critic_obs(
            jnp.ones((3, 4)),
            jnp.ones((7,)),
            "bad_variant",
        )


def test_sample_categorical_stays_int32_with_x64_enabled():
    with jax.enable_x64(True):
        action, log_prob = sample_categorical(
            jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float32),
            jax.random.PRNGKey(8),
        )

    assert action.dtype == jnp.int32
    assert log_prob.dtype == jnp.float32


def test_evaluation_discrete_primal_template_loads_training_checkpoint(tmp_path):
    config = SimpleNamespace(
        action_type="discrete",
        action_nbins=5,
        init_log_std=0.0,
        policy_variant="ippo",
    )
    env = SimpleNamespace(
        num_agents=1,
        action_spaces={"agent": Box(-1.0, 1.0, (1,))},
    )
    observations = jnp.ones((1, 3), dtype=jnp.float32)

    training_model = MARLPolicy(
        num_agents=1,
        action_dim=config.action_nbins,
        action_type=config.action_type,
        init_log_std=config.init_log_std,
        policy_variant=config.policy_variant,
    )
    training_params = training_model.init(
        jax.random.PRNGKey(1),
        observations,
        observations,
    )
    checkpoint_path, _ = save_model(
        training_params,
        "discrete_primal",
        str(tmp_path),
    )

    evaluation_model = _build_primal_policy(config, env, ("agent",))
    evaluation_template = evaluation_model.init(
        jax.random.PRNGKey(2),
        observations,
        observations,
    )
    restored_params = load_model(checkpoint_path, evaluation_template)
    logits, _ = evaluation_model.apply(
        restored_params,
        observations,
        observations,
    )

    assert logits.shape == (1, config.action_nbins)
    assert jax.tree.structure(restored_params) == jax.tree.structure(
        training_params
    )
    assert jax.tree.map(lambda value: value.shape, restored_params) == jax.tree.map(
        lambda value: value.shape,
        training_params,
    )


def test_evaluation_continuous_primal_uses_environment_action_dimension():
    config = SimpleNamespace(
        action_type="continuous",
        action_nbins=7,
        init_log_std=0.0,
        policy_variant="ippo",
    )
    env = SimpleNamespace(
        num_agents=1,
        action_spaces={"agent": Box(-1.0, 1.0, (2,))},
    )
    observations = jnp.ones((1, 3), dtype=jnp.float32)
    model = _build_primal_policy(config, env, ("agent",))
    params = model.init(
        jax.random.PRNGKey(3),
        observations,
        observations,
    )

    action_means, _, _ = model.apply(params, observations, observations)

    assert action_means.shape == (1, 2)


def test_evaluation_greedy_actions_stay_int32_with_x64_enabled():
    with jax.enable_x64(True):
        primal_actions = _greedy_discrete_actions(
            jnp.asarray([[0.1, 0.3, 0.2]], dtype=jnp.float32)
        )[:, None]
        ippo_actions = _greedy_discrete_actions(
            jnp.asarray([[[0.1, 0.3], [0.9, 0.2]]], dtype=jnp.float32)
        )

    assert primal_actions.shape == (1, 1)
    assert ippo_actions.shape == (1, 2)
    assert primal_actions.dtype == jnp.int32
    assert ippo_actions.dtype == jnp.int32


@pytest.mark.parametrize("policy_variant", ("ippo", "mappo_homo", "mappo_het"))
@pytest.mark.parametrize("action_type", ("continuous", "discrete"))
def test_policy_variants_consume_one_global_observation(
    policy_variant,
    action_type,
):
    num_agents, obs_dim, global_dim, num_types = 3, 4, 7, 2
    local_obs = jnp.ones((num_agents, obs_dim), dtype=jnp.float32)
    global_obs = jnp.arange(global_dim, dtype=jnp.float32)
    type_one_hot = jnp.eye(num_agents, num_types, dtype=jnp.float32)
    critic_obs = make_critic_obs(
        local_obs,
        global_obs,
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
    params = model.init(
        jax.random.PRNGKey(3),
        local_obs,
        critic_obs,
    )

    output = jax.jit(model.apply)(params, local_obs, critic_obs)

    assert output[0].shape == (num_agents, action_dim)
    assert output[1].shape == (num_agents,)
    if action_type == "continuous":
        assert output[2].shape == (num_agents, action_dim)


# ==============================================================================
# build_type_signature_one_hot
# ==============================================================================


def test_build_type_signature_one_hot_single_type():
    one_hot, order = build_type_signature_one_hot(["battery", "battery", "battery"])
    assert order == ("battery",)
    assert one_hot.shape == (3, 1)
    np.testing.assert_array_equal(one_hot, jnp.ones((3, 1)))


def test_build_type_signature_one_hot_multiple_types():
    one_hot, order = build_type_signature_one_hot(["battery", "heat_pump", "battery"])
    assert order == ("battery", "heat_pump")
    assert one_hot.shape == (3, 2)
    expected = jnp.array([[1, 0], [0, 1], [1, 0]], dtype=jnp.float32)
    np.testing.assert_array_equal(one_hot, expected)


def test_build_type_signature_one_hot_ordering_follows_first_seen():
    _, order = build_type_signature_one_hot(["gen", "battery", "heat_pump"])
    assert order == ("gen", "battery", "heat_pump")


# ==============================================================================
# get_active_constraint_weights — dual mode
# ==============================================================================


def test_get_active_constraint_weights_uses_lrs_for_dual_mode():
    config = TrainingConfig(
        constraint_mode="dual",
        constraint_lrs={"soc_step": 2.0},
        constraint_coeffs={"soc_step": 99.0},
    )
    assert get_active_constraint_weights(config) == {"soc_step": 2.0}


# ==============================================================================
# _dual_update_step — edge cases
# ==============================================================================


def test_dual_update_step_negative_violations_clamped_to_zero(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    updated = trainer._dual_update_step(
        trainer.dual_state,
        jnp.full(trainer.n_constraints, -5.0, dtype=jnp.float32),
    )
    # All lambdas start at 0; lr * (-5.0) would go negative — must clamp to 0.
    np.testing.assert_array_equal(
        np.asarray(updated["lambdas"]),
        np.zeros(trainer.n_constraints, dtype=np.float32),
    )


def test_dual_update_step_zero_violations_leaves_lambdas_unchanged(
    minimal_dual_trainer,
):
    trainer = minimal_dual_trainer
    updated = trainer._dual_update_step(
        trainer.dual_state,
        jnp.zeros(trainer.n_constraints, dtype=jnp.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(updated["lambdas"]),
        np.asarray(trainer.dual_state["lambdas"]),
    )


# ==============================================================================
# _compute_gae — numerical correctness
# ==============================================================================


def test_compute_gae_zero_discount_ignores_final_value(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    # A terminal transition has discount=0, so its advantage does not bootstrap.
    f32 = jnp.float32
    rewards = jnp.array([[2.0]], dtype=f32)  # float32 (T=1, A=1)
    values = jnp.array([[1.0]], dtype=f32)
    discounts = jnp.array([0.0], dtype=f32)
    valid = jnp.array([True])
    final_values = jnp.array([jnp.nan], dtype=f32)

    adv, tgt = trainer._compute_gae(
        rewards,
        values,
        discounts,
        valid,
        final_values,
    )

    np.testing.assert_allclose(float(adv[0, 0]), 1.0, rtol=1e-5)  # reward - value
    np.testing.assert_allclose(float(tgt[0, 0]), 2.0, rtol=1e-5)  # reward


def test_compute_gae_unit_discount_bootstraps_final_value(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    gamma = trainer.config.gamma
    f32 = jnp.float32
    rewards = jnp.array([[1.0]], dtype=f32)
    values = jnp.array([[0.0]], dtype=f32)
    discounts = jnp.array([1.0], dtype=f32)
    valid = jnp.array([True])
    final_values = jnp.array([2.0], dtype=f32)

    adv, _ = trainer._compute_gae(
        rewards,
        values,
        discounts,
        valid,
        final_values,
    )

    # delta = reward + gamma * discount * final_value - value
    # Initial gae carry is 0, so gae = delta.
    expected_adv = 1.0 + gamma * 2.0
    np.testing.assert_allclose(float(adv[0, 0]), expected_adv, rtol=1e-5)


def test_compute_gae_ignores_early_termination_fillers(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    rewards = jnp.array([[2.0], [jnp.nan], [jnp.nan]], dtype=jnp.float32)
    values = jnp.array([[1.0], [jnp.nan], [jnp.nan]], dtype=jnp.float32)
    discounts = jnp.zeros((3,), dtype=jnp.float32)
    valid = jnp.array([True, False, False])

    advantages, targets = trainer._compute_gae(
        rewards,
        values,
        discounts,
        valid,
        jnp.array([jnp.nan], dtype=jnp.float32),
    )

    np.testing.assert_allclose(
        np.asarray(advantages[:, 0]),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(targets[:, 0]),
        np.array([2.0, 0.0, 0.0], dtype=np.float32),
    )


def test_ppo_metrics_ignore_early_termination_fillers(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    num_agents = trainer.num_agents
    obs_dim = trainer.agent_obs_dims[0]
    global_dim = trainer.global_obs_dim

    def run_update(num_rows, valid):
        local_obs = jnp.zeros(
            (num_rows, num_agents, obs_dim),
            dtype=jnp.float32,
        )
        global_obs = jnp.zeros((num_rows, global_dim), dtype=jnp.float32)
        actions = jnp.zeros(
            (num_rows, num_agents, trainer.agent_action_dims[0]),
            dtype=jnp.float32,
        )
        agent_values = jnp.arange(
            num_rows * num_agents,
            dtype=jnp.float32,
        ).reshape(num_rows, num_agents)
        advantages = agent_values + 1.0
        targets = agent_values + 0.5
        return trainer._ppo_update_epochs(
            trainer.params,
            trainer.opt_state,
            jax.random.PRNGKey(11),
            local_obs,
            global_obs,
            actions,
            jnp.zeros((num_rows, num_agents), dtype=jnp.float32),
            advantages,
            targets,
            agent_values,
            valid,
        )

    base = run_update(2, jnp.asarray([True, True]))
    padded = run_update(4, jnp.asarray([True, True, False, False]))

    for padded_metric, base_metric in zip(padded[2:], base[2:]):
        np.testing.assert_allclose(padded_metric, base_metric, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("num_rows", "num_minibatches", "message"),
    [
        (2, 0, "positive integer"),
        (1, 2, "cannot exceed"),
        (3, 2, "must be divisible"),
    ],
)
def test_ppo_rejects_minibatches_that_would_drop_rollout_rows(
    minimal_dual_trainer,
    monkeypatch,
    num_rows,
    num_minibatches,
    message,
):
    trainer = minimal_dual_trainer
    monkeypatch.setattr(trainer.config, "num_minibatches", num_minibatches)
    local_obs = jnp.zeros(
        (num_rows, trainer.num_agents, trainer.agent_obs_dims[0]),
        dtype=jnp.float32,
    )
    global_obs = jnp.zeros(
        (num_rows, trainer.global_obs_dim),
        dtype=jnp.float32,
    )
    actions = jnp.zeros(
        (num_rows, trainer.num_agents, trainer.agent_action_dims[0]),
        dtype=jnp.float32,
    )
    agent_values = jnp.zeros(
        (num_rows, trainer.num_agents),
        dtype=jnp.float32,
    )

    with pytest.raises(ValueError, match=message):
        trainer._ppo_update_epochs(
            trainer.params,
            trainer.opt_state,
            jax.random.PRNGKey(12),
            local_obs,
            global_obs,
            actions,
            agent_values,
            agent_values,
            agent_values,
            agent_values,
            jnp.ones((num_rows,), dtype=jnp.bool_),
        )


def test_all_invalid_minibatch_preserves_adam_state_after_valid_update(
    minimal_dual_trainer,
):
    trainer = minimal_dual_trainer
    num_rows = 2
    local_obs = jnp.ones(
        (num_rows, trainer.num_agents, trainer.agent_obs_dims[0]),
        dtype=jnp.float32,
    )
    global_obs = jnp.ones(
        (num_rows, trainer.global_obs_dim),
        dtype=jnp.float32,
    )
    actions = jnp.zeros(
        (
            num_rows,
            trainer.num_agents,
            trainer.agent_action_dims[0],
        ),
        dtype=jnp.float32,
    )
    old_log_probs = jnp.zeros(
        (num_rows, trainer.num_agents), dtype=jnp.float32
    )
    advantages = jnp.arange(
        1,
        num_rows * trainer.num_agents + 1,
        dtype=jnp.float32,
    ).reshape(num_rows, trainer.num_agents)
    targets = jnp.ones(
        (num_rows, trainer.num_agents), dtype=jnp.float32
    )
    old_values = jnp.zeros_like(targets)

    valid_result = trainer._ppo_update_epochs(
        trainer.params,
        trainer.opt_state,
        jax.random.PRNGKey(20),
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
            jax.tree.leaves(trainer.params),
            jax.tree.leaves(updated_params),
            strict=True,
        )
    )

    # Calling Adam with zero gradients would still apply its stored momentum.
    zero_grads = jax.tree.map(jnp.zeros_like, updated_params)
    momentum_updates, _ = trainer.tx.update(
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

    invalid_result = trainer._ppo_update_epochs(
        updated_params,
        updated_opt_state,
        jax.random.PRNGKey(21),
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
