"""Use the physical settings from Figure 4 and keep tutorial runs separate."""

import os

from figure4 import experiment
from sageflex.algorithms.gradmap import GRADMAP
from sageflex.algorithms.qmix import QMIX


def training_case(environment, algorithm):
    config = experiment(environment, algorithm=algorithm)
    config.update(
        data_path="tutorial_three_sites",
        runs_directory=os.getenv("SAGEFLEX_TUTORIAL_OUTPUT_ROOT", "runs/tutorials"),
        run_name=f"{environment}_{algorithm.name}",
    )
    if algorithm is QMIX:
        config.update(
            action_type="discrete", discrete_action_bins=9,
            learning_rate=0.0003, n_step=8, gradient_steps_per_update=8,
            replay_batch_size=4096, epsilon_anneal_updates=240,
        )
    elif algorithm is not GRADMAP:
        config.update(
            initial_log_std=-2.0, entropy_coefficient=0.001,
            ppo_epochs=4, num_minibatches=1,
        )
    if os.getenv("SAGEFLEX_TUTORIAL_MODE") == "ci":
        config.update(num_parallel_envs=4, training_updates=2, validation_interval_chunks=1)
        if algorithm is GRADMAP:
            config.update(episode_batch_size=4, proximal_updates=2)
        elif algorithm is QMIX:
            config.update(learning_starts=32, replay_batch_size=32, replay_capacity=512)
    return config
