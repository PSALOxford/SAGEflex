"""Use the same charging sites with the project learner."""

from conf.mappo import config as charging
from algorithms.maddpg import MADDPG

config = dict(charging)
config["total_updates"] = config.pop("training_updates")
config.pop("learning_rate")
config.update(
    algorithm=MADDPG,
    actor_learning_rate=3e-4, critic_learning_rate=1e-3,
    replay_batch_size=config["num_parallel_envs"] * config["steps_per_environment_per_update"],
    replay_capacity=65536, n_step=8, gradient_steps_per_update=16,
    uniform_warmup_updates=5, exploration_initial_std=0.3, exploration_decay_updates=350,
)
