from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.ippo import (
    IPPOTrainer,
    TrainingConfig,
    apply_policy,
    build_policy_network,
    init_policy_params,
)
from sageflex.algorithms.primal_dual_marl import stack_agent_obs
from sageflex.algorithms.util import (
    episode_next_time_indices,
    slice_episode_step,
)
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.envs import make_env
from sageflex.utils.artifacts import load_model, save_model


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
    return GrainEpisodeProvider(
        agent_configs=_agent_configs(),
        profile_data=_profile_data(),
        episode_length=episode_length,
        episodes_per_batch=1,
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
    model = build_policy_network(config, env)
    episode_batch = next(iter(config.episode_provider))
    params = init_policy_params(
        model,
        config,
        env,
        jax.random.PRNGKey(0),
        episode_batch,
    )

    initial_steps = slice_episode_step(episode_batch, 0)
    first_episode_step = jax.tree.map(lambda values: values[0], initial_steps)
    obs, _ = env.reset(
        jax.random.PRNGKey(1),
        episode_step=first_episode_step,
    )
    assert env.action_spaces["home_0"].shape == (2,)
    assert obs["home_0"].shape == (16,)
    obs_stack = stack_agent_obs(obs, tuple(env.agents))
    action_means, values, log_stds = apply_policy(model, params, obs_stack)

    assert action_means.shape[0] == env.num_agents
    assert values.shape[0] == env.num_agents
    assert log_stds.shape[0] == env.num_agents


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
    model = build_policy_network(config, env)
    episode_batch = next(iter(config.episode_provider))
    params = init_policy_params(
        model,
        config,
        env,
        jax.random.PRNGKey(10),
        episode_batch,
    )
    initial_step = jax.tree.map(
        lambda values: values[0],
        slice_episode_step(episode_batch, 0),
    )
    observations, _ = env.reset(
        jax.random.PRNGKey(11),
        episode_step=initial_step,
    )
    # Public observations stack to float32 (A, O) before policy application.
    observation_batch = stack_agent_obs(observations, tuple(env.agents))
    expected_outputs = apply_policy(model, params, observation_batch)

    checkpoint_path, _ = save_model(params, "phase0_ippo", str(tmp_path))
    restored_params = load_model(checkpoint_path, params)
    restored_outputs = apply_policy(model, restored_params, observation_batch)

    for expected, restored in zip(expected_outputs, restored_outputs, strict=True):
        np.testing.assert_array_equal(restored, expected)


def test_ippo_trainer_runs_multiple_updates(capsys):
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
    trainer = IPPOTrainer(config)
    np.testing.assert_allclose(
        np.asarray(trainer.agent_constraint_coeffs),
        np.array([1.5, 2.5, 3.5, 4.5, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(trainer.global_constraint_coeffs),
        np.array([5.5], dtype=np.float32),
    )
    params, history = trainer.train()
    training_output = capsys.readouterr().out

    assert "Policy after 0/3 updates | Cost:" in training_output
    assert "Policy after 1/3 updates" not in training_output
    assert "Policy after 2/3 updates | Cost:" in training_output
    assert len(history["cost"]) == 3
    assert len(history["actor_loss"]) == 3
    assert len(history["critic_loss"]) == 3
    assert len(history["entropy"]) == 3
    assert "vio_soc_step" in history
    assert "vio_soc_end" in history
    assert "vio_temp_step" in history
    assert "vio_temp_end" in history
    assert "vio_substation" in history
    assert len(history["vio_soc_step"]) == 3
    assert len(jax.tree_util.tree_leaves(params)) > 0


@pytest.mark.parametrize("print_every", [0, -1])
def test_ippo_trainer_rejects_nonpositive_print_interval(print_every):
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
    trainer = IPPOTrainer(config)

    with pytest.raises(ValueError, match="print_every must be a positive integer"):
        trainer.train(warmup=False)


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
    trainer = IPPOTrainer(config)
    batch_a = trainer._next_episode_batch()
    batch_b = jax.tree.map(lambda values: values, batch_a)
    batch_b["demand"]["demand"] = (
        batch_b["demand"]["demand"] + jnp.float32(2.0)
    )

    rollout_key = jax.random.PRNGKey(123)
    state_a = trainer._init_rollout_state_jit(rollout_key, batch_a)
    state_b = trainer._init_rollout_state_jit(rollout_key, batch_b)
    assert not any(
        name.endswith("_ts") for name in state_a.env_state.__dataclass_fields__
    )

    _, traj_a, _ = trainer._collect_trajectories_jit(
        trainer.params,
        state_a,
        batch_a,
    )
    _, traj_b, _ = trainer._collect_trajectories_jit(
        trainer.params,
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
