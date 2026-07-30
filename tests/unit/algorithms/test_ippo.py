import jax
import numpy as np
from pathlib import Path
import shutil

from sageflex.algorithms.ippo import (
    IPPOTrainer,
    TrainingConfig,
    apply_policy,
    build_policy_network,
    init_policy_params,
)
from sageflex.algorithms.primal_dual_marl import stack_agent_obs
from sageflex.data.providers import InMemoryEpisodeProvider
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.training_store import BuildTrainingStoreArgs, build_training_store
from sageflex.envs import make_training_env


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
            ],
        }
    ]


def _provider(episode_length: int = 96) -> InMemoryEpisodeProvider:
    return InMemoryEpisodeProvider(
        data_path=Path("src/sageflex/data/envs/example_2_nodes_csv"),
        num_devices=2,
        episode_length=episode_length,
        episodes_per_batch=1,
    )


def _grain_provider(data_path: Path) -> GrainEpisodeProvider:
    return GrainEpisodeProvider(
        data_path=data_path,
        episodes_per_batch=1,
        seed=42,
    )


def test_ippo_policy_builds_for_grouped_hems_env():
    config = TrainingConfig(
        network_name="hems",
        episodes_per_batch=1,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        data_size=5,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        episode_provider=_provider(),
    )
    env = make_training_env(config, mode="test")
    model = build_policy_network(config, env)
    episode_batch = next(iter(config.episode_provider))
    env.set_active_episode_batch(episode_batch)
    params = init_policy_params(
        model,
        config,
        env,
        jax.random.PRNGKey(0),
        episode_batch,
    )

    obs, _ = env.reset(jax.random.PRNGKey(1))
    obs_stack = stack_agent_obs(obs, tuple(env.agents))
    action_means, values, log_stds = apply_policy(model, params, obs_stack)

    assert action_means.shape[0] == env.num_agents
    assert values.shape[0] == env.num_agents
    assert log_stds.shape[0] == env.num_agents


def test_ippo_trainer_runs_single_update():
    config = TrainingConfig(
        network_name="hems",
        episodes_per_batch=1,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        num_minibatches=1,
        data_size=5,
        test_prop=1 / 5,
        constraint_coeffs={
            "soc_step": 1.5,
            "soc_end": 2.5,
            "temp_step": 3.5,
            "temp_end": 4.5,
            "substation": 5.5,
        },
        agent_configs=_agent_configs(),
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

    assert len(history["cost"]) == 1
    assert len(history["actor_loss"]) == 1
    assert len(history["critic_loss"]) == 1
    assert len(history["entropy"]) == 1
    assert "vio_soc_step" in history
    assert "vio_soc_end" in history
    assert "vio_temp_step" in history
    assert "vio_temp_end" in history
    assert "vio_substation" in history
    assert len(history["vio_soc_step"]) == 1
    assert len(jax.tree_util.tree_leaves(params)) > 0


def test_ippo_rollout_state_persists_across_updates():
    config = TrainingConfig(
        network_name="hems",
        episodes_per_batch=1,
        num_envstep_per_update=48,
        num_primal_steps=1,
        ppo_epochs=1,
        num_minibatches=1,
        data_size=5,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        episode_provider=_provider(),
    )
    trainer = IPPOTrainer(config)
    episode_batch = trainer._next_episode_batch_with_epoch_rollover()
    trainer.env.set_active_episode_batch(episode_batch)
    rollout_state = trainer._init_rollout_state(jax.random.PRNGKey(123), episode_batch)

    assert np.asarray(rollout_state.env_state.t).item() == 0

    rollout_state, first_traj, _ = trainer._collect_trajectories(trainer.params, rollout_state)
    assert np.asarray(rollout_state.env_state.t).item() == 48
    assert not np.asarray(first_traj.done).any()

    rollout_state, second_traj, _ = trainer._collect_trajectories(trainer.params, rollout_state)
    assert np.asarray(second_traj.done).any()
    assert np.asarray(rollout_state.env_state.t).item() == 0


def test_ippo_trainer_runs_single_update_with_grain_provider(tmp_path: Path):
    dataset = tmp_path / "example_2_nodes_csv"
    shutil.copytree("src/sageflex/data/envs/example_2_nodes_csv", dataset)
    build_training_store(
        BuildTrainingStoreArgs(
            dataset_dir=dataset,
            test_prop=1 / 5,
            validation_prop=0.0,
            seed=42,
            verify_samples=2,
        )
    )
    config = TrainingConfig(
        network_name="hems",
        episodes_per_batch=1,
        num_envstep_per_update=2,
        num_primal_steps=1,
        ppo_epochs=1,
        num_minibatches=1,
        data_size=5,
        test_prop=1 / 5,
        agent_configs=_agent_configs(),
        episode_provider=_grain_provider(dataset),
    )
    trainer = IPPOTrainer(config)
    _, history = trainer.train()
    assert len(history["cost"]) == 1


def test_ippo_episode_provider_samples_with_replacement_for_large_batches():
    provider = _provider()
    provider.episodes_per_batch = 999

    batch = next(iter(provider))

    assert batch["demand"].shape[0] == 999
    assert batch["solar"].shape[0] == 999
