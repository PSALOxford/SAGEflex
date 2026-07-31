import pytest
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path

from sageflex.algorithms.primal_dual_marl import (
    MARLTrainer,
    TrainingConfig,
    get_active_constraint_weights,
    normalize_policy_variant,
    make_critic_obs,
    build_type_signature_one_hot,
)
from sageflex.data.providers import GrainEpisodeProvider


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
    return GrainEpisodeProvider(
        agent_configs=_agent_configs(),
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

    expected = np.array([1.5, 2.5, 3.5, 4.5, 0.0, 5.5], dtype=np.float32)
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
        jnp.array([3.0, 10.0, 10.0, 10.0, 10.0, 0.5], dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        np.asarray(updated["lambdas"]),
        np.array([6.0, 0.0, 0.0, 0.0, 0.0, 2.0], dtype=np.float32),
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

    obs, _, _, _, _, dones, _, _ = rollout
    assert obs.shape[:2] == (1, trainer.episode_length)
    assert dones.shape == (1, trainer.episode_length)
    assert bool(np.asarray(dones)[0, -1])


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
    result = make_critic_obs(obs, "ippo")
    np.testing.assert_array_equal(result, obs)


def test_make_critic_obs_mappo_homo_flattens_to_1d():
    obs = jnp.ones((3, 4))
    result = make_critic_obs(obs, "mappo_homo")
    assert result.shape == (12,)


def test_make_critic_obs_mappo_het_shape_with_one_hot():
    N, D, T = 3, 4, 2
    obs = jnp.ones((N, D))
    one_hot = jnp.eye(N, T)
    result = make_critic_obs(obs, "mappo_het", one_hot)
    # global_tiled (N, N*D) + obs (N, D) + one_hot (N, T)
    assert result.shape == (N, N * D + D + T)


def test_make_critic_obs_mappo_het_shape_without_one_hot():
    N, D = 3, 4
    obs = jnp.ones((N, D))
    result = make_critic_obs(obs, "mappo_het")
    assert result.shape == (N, N * D + D)


def test_make_critic_obs_invalid_variant_raises():
    with pytest.raises(ValueError, match="Unsupported policy_variant"):
        make_critic_obs(jnp.ones((3, 4)), "bad_variant")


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


def test_compute_gae_terminal_done_ignores_final_value(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    # A single terminal timestep: done=True must zero out the bootstrap term,
    # making advantage == reward - value regardless of final_value.
    f32 = jnp.float32
    rewards = jnp.array([[2.0]], dtype=f32)  # (T=1, N=1)
    values = jnp.array([[1.0]], dtype=f32)
    dones = jnp.array([True])
    final_values = jnp.array([999.0], dtype=f32)  # multiplied by (1 - done) = 0

    adv, tgt = trainer._compute_gae(rewards, values, dones, final_values)

    np.testing.assert_allclose(float(adv[0, 0]), 1.0, rtol=1e-5)  # reward - value
    np.testing.assert_allclose(float(tgt[0, 0]), 2.0, rtol=1e-5)  # reward


def test_compute_gae_nonterminal_bootstraps_final_value(minimal_dual_trainer):
    trainer = minimal_dual_trainer
    gamma = trainer.config.gamma
    # Single non-terminal step: advantage must include gamma * final_value.
    f32 = jnp.float32
    rewards = jnp.array([[1.0]], dtype=f32)
    values = jnp.array([[0.0]], dtype=f32)
    dones = jnp.array([False])
    final_values = jnp.array([2.0], dtype=f32)

    adv, _ = trainer._compute_gae(rewards, values, dones, final_values)

    # delta = reward + gamma * final_value * (1 - done) - value
    # Initial gae carry is 0, so gae = delta.
    expected_adv = 1.0 + gamma * 2.0
    np.testing.assert_allclose(float(adv[0, 0]), expected_adv, rtol=1e-5)
